import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from MuellerLib import *
from tifffile import imwrite, imread, TiffFile
from tqdm import tqdm
import argparse
import pandas as pd
from scipy import ndimage, optimize
from scipy.ndimage import convolve

PARAM_NAMES = ["A", "x0", "y0", "sx", "sy", "theta", "offset"]

def gauss2d(p, x, y):
    A, x0, y0, sx, sy, th, off = p
    c, s = np.cos(th), np.sin(th)
    dx, dy = x - x0, y - y0
    xr = dx * c + dy * s
    yr = -dx * s + dy * c
    return A * np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2)) + off


def fit_gauss2d_samples(img, N, seed=None):
    img = img.astype(float)
    rng = np.random.default_rng(seed)

    # N zufällige Pixel (ohne Zurücklegen)
    idx = rng.choice(img.size, size=N, replace=False)
    ys, xs = np.unravel_index(idx, img.shape)
    z = img[ys, xs]

    # Startwerte wie vorher (aus dem ganzen Bild)
    y0, x0 = ndimage.center_of_mass(img - img.min())
    off = img.min()
    A = img.max() - off
    s = max(img.shape) / 6
    p0 = [A, x0, y0, s, s, 0.0, off]
    h, w = img.shape
    #          A,        x0, y0, sx,   sy,   theta,  offset
    lower = [0,         0,  0,  1,    1,    -np.pi/2, img.min() - 10]
    upper = [np.inf,    w,  h,  w,    h,     np.pi/2, img.max()]

    res = optimize.least_squares(
        lambda p: gauss2d(p, xs, ys) - z,
        p0,
        bounds=(lower, upper),
    )
    return dict(zip(PARAM_NAMES, res.x))


def getFaktorArray(TilesArray):
    m, n, o = TilesArray.shape # l,m,n,o = temp.shape
    odds = np.empty((m, int(n/2), o), dtype=TilesArray.dtype)
    odds[0::2,:] = TilesArray[0::2, 1::2,:]  # 01 03 05 ...
    odds[1::2,:] = TilesArray[1::2, 0::2,:]  # 10 12 14 ...
    faktoren = np.empty((m, int(n/2), o), dtype=np.float32)
    for i in range(36):
        img = odds[:,:,i]
        params = fit_gauss2d_samples(img, N=5000, seed=42)
        p = [params[k] for k in PARAM_NAMES]
        y, x = np.indices(img.shape)
        peak = gauss2d(p, x, y).max()
        # faktor = peak / img
        faktoren[:,:,i] = peak / img
    faktoren = green_to_full(faktoren)
    FaktorArray = np.mean(faktoren, axis=2)
    FaktorArray = green_channel(FaktorArray)
    return FaktorArray

def loadFaktorArray(calibrationPath):
    faktorArray = np.loadtxt(f"{calibrationPath}/faktorArray.npy")
    return faktorArray

ROOT = Path(__file__).resolve()

parser = argparse.ArgumentParser()
parser.add_argument("-m", "--measurement-inputs", type=Path, required=True, help="filename in the measurement directory, \"all\" for processing all Directories within the measurement directory")
parser.add_argument("-s", "--session-name", type=Path, required=True, help="Filename of the session within the auswertung directory")
parser.add_argument("--scraps", type=int, nargs='?', default=False, help="only creates scrap images")
parser.add_argument("-etc","--expTimeCal", type=int, nargs='?', default=10, help="Exposuretime of Calibration measurements")
parser.add_argument("-etm","--expTimeMeasurement", type=int, nargs='?', default=10, help="Exposuretime of measurements")
parser.add_argument("-c", "--calibrated", action="store_true", help="if -c is provided no new Calibration will take place")
args = parser.parse_args()

exposureTimeCalibration = args.expTimeCal
exposureTimeMeasurement = args.expTimeMeasurement

directory = f"auswertung/{args.session_name}/mueller/raw"
full_path = f"./{directory}/{args.measurement_inputs}"


# Bilder Zerlegen 
if args.scraps != False:
    tileOrdner = [p for p in Path(full_path).iterdir() if p.is_dir()]
    for tile in tqdm(tileOrdner):
        scrap_path = Path(f"{directory}/{args.measurement_inputs}_scraps/{tile.name}")
        scrap_path.mkdir(parents=True, exist_ok=True)
        for file in getFilesOfType(f"{tile}", ".tiff"):
            with TiffFile(f"{tile}/{file}") as tif:
                imgarray = np.array(tif.pages[0].asarray())[:args.scraps, :args.scraps]
                imwrite(f"{directory}/{args.measurement_inputs}_scraps/{tile.name}/{file}", imgarray) 
    print("scraps created! \n" \
    f"find them under {directory}/{args.measurement_inputs}_scraps")
    exit()

# Calibrationsskript
calibrationPath = f"./auswertung/{args.session_name}/mueller/calibration/EV/"
maskDataPath = f"./auswertung/{args.session_name}/mueller/calibration/deadPixel"
if not args.calibrated:
    maskPixel = getMask(maskDataPath)
    print(f"Es werden {np.sum(maskPixel)} Pixel bei der Calibration ausgeschlossen!")
    calibrationDirs = sorted([p for p in Path(calibrationPath).iterdir() if p.is_dir()],
                         key=lambda p: p.name.lower())
    calibrationData = np.zeros((4,36))
    print(f"Calibrations ordner Reihenfolge: {[direc.name for direc in calibrationDirs]}")
    for i in tqdm(range(4)):
        temp = np.array(load_tile(f"{calibrationDirs[i]}"), dtype=np.float32)
        if i == 0:
            faktorArray = getFaktorArray(temp)
            np.savetxt(f"{calibrationPath}/faktorArray.npy", faktorArray)
        temp = temp * faktorArray[:,:, np.newaxis]
        m, n, o = temp.shape # l,m,n,o = temp.shape
        # evens = np.empty((m, int(n/2), o), dtype=temp.dtype)
        # evens[0::2,:] = temp[0::2, 0::2,:]   # gerade Zeilen: Spalten 0, 2, 4, ...
        # evens[1::2,:] = temp[1::2, 1::2,:]   # ungerade Zeilen: Spalten 1, 3, 5, ...
        odds = np.empty((m, int(n/2), o), dtype=temp.dtype)
        odds[0::2,:] = temp[0::2, 1::2,:]  # 01 03 05 ...
        odds[1::2,:] = temp[1::2, 0::2,:]  # 10 12 14 ...
        # odds[odds > 256] = 256 # MUSS ANGEPASST WERDEN FÜR SINNVOLLE MAXIMALWERTE !!!
        # for j in range(36):
        #     odds[maskPixel, j] = np.nan
        odds[maskPixel, :] = np.nan
        # means = np.array([np.ma.array(odds[:,:,i], mask=maskPixel).mean() for i in range(36)])
        calibrationData[i, :] = np.nanmean(odds.reshape(-1, 36), axis=0, dtype=np.float32)# means # np.mean(odds.reshape(-1, 36), axis=0)
    calibrationData = calibrationData.reshape(4, 6, 6)*exposureTimeMeasurement/exposureTimeCalibration
    Proben = np.array([np.eye(4), MuellerLinearPolarizer(0), MuellerLinearPolarizer(45), MuellerRetarder(90,0)])
    A, W, eps, s = ecm_calibrate(calibrationData, Proben)
    np.savetxt(f"{calibrationPath}/calibrationMatrixA.txt", A)
    np.savetxt(f"{calibrationPath}/calibrationMatrixW.txt", W)
else:
    A = np.loadtxt(f"{calibrationPath}/calibrationMatrixA.txt")
    W = np.loadtxt(f"{calibrationPath}/calibrationMatrixW.txt")

# Auswertungsskript
# ERINNERUNG
# directory = f"auswertung/{args.session_name}/mueller/raw"
# full_path = f"./{directory}/{args.measurement_inputs}"
# tileOrdner = [p for p in Path(full_path).iterdir() if p.is_dir()]

if args.measurement_inputs == Path("all"):
    sampleDirs = sorted(p for p in Path(directory).iterdir() if p.is_dir())
else:
    sampleDirs = [Path(f"{directory}/{args.measurement_inputs}")]

for sample in tqdm(sampleDirs):
    # sample_path = f"./{directory}/{sample}"
    tileOrdner = sorted(p for p in Path(sample).iterdir() if p.is_dir())
    ergebnis_dir = f"auswertung/{args.session_name}/mueller/ergebnisse/{sample.name}"
    FaktorArray = loadFaktorArray(calibrationPath)
    for directory in tqdm(tileOrdner):
        SRes = load_tile(directory)
        SRes = SRes * FaktorArray[:,:, np.newaxis]
        m, n, o = SRes.shape
        MuellerReconst = reconstMueller(A, SRes, W)
        try:
            retardierung, orientierung, diattenuation, diattenAngle = differentialDecompositionFull(MuellerReconst)
            retardierung = retardierung.reshape((m, n))
            orientierung = orientierung.reshape((m, n))
            diattenuation = diattenuation.reshape((m, n)) 
            diattenAngle = diattenAngle.reshape((m, n))
            Res_path = Path(f"{ergebnis_dir}/{directory.name}_differentiell")
            Res_path.mkdir(parents=True, exist_ok=True)
            FilePath = f"{ergebnis_dir}/{directory.name}_differentiell/{args.session_name}_{directory.name}"
            imwrite(f"{FilePath}_retardierung.tiff", retardierung.astype(np.float32), compression=None) 
            imwrite(f"{FilePath}_orientierung.tiff", orientierung.astype(np.float32), compression=None) 
            imwrite(f"{FilePath}_diattenuation.tiff", diattenuation.astype(np.float32), compression=None) 
            imwrite(f"{FilePath}_diattenAngle.tiff", diattenAngle.astype(np.float32), compression=None) 
        except Exception as e :
            print(f"Differentielle zerlegung nicht geglückt: {e}")
        try:
            diatenuation, depolarisation, retardierung, circ_Ret, orientierung,  = lu_chipman_svd(MuellerReconst) # D, depol, lin_ret, circ_ret, orientation
            retardierung = retardierung.reshape((m, n))
            orientierung = orientierung.reshape((m, n))
            diatenuation = diatenuation.reshape((m, n)) 
            depolarisation = depolarisation.reshape((m, n))
            circ_Ret = circ_Ret.reshape((m, n))
            Res_path = Path(f"{ergebnis_dir}/{directory.name}_polar")
            Res_path.mkdir(parents=True, exist_ok=True)
            FilePath = f"{ergebnis_dir}/{directory.name}_polar/{args.session_name}_{directory.name}"
            imwrite(f"{FilePath}_retardierung.tiff", retardierung.astype(np.float32), compression=None)
            imwrite(f"{FilePath}_orientierung.tiff", orientierung.astype(np.float32), compression=None) 
            imwrite(f"{FilePath}_diatenuation.tiff", diatenuation.astype(np.float32), compression=None) 
            imwrite(f"{FilePath}_depolarisation.tiff", depolarisation.astype(np.float32), compression=None) 
            imwrite(f"{FilePath}circRet.tiff", circ_Ret.astype(np.float32), compression=None) 
        except Exception as e :
            print(f"Polare zerlegung nicht geglückt: {e}")
        RecImage = MuellerReconst.reshape(m, n, 4, 4)
        RecImage = RecImage.transpose(2, 0, 3, 1)
        RecImage = RecImage.reshape(4*m, 4*n)
        Res_path = Path(f"{ergebnis_dir}")
        Res_path.mkdir(parents=True, exist_ok=True)
        imwrite(f"{ergebnis_dir}/{directory.name}_MuellerMatrix.tiff", RecImage.astype(np.float32), compression=None)




# Uncalibrated Matrcies, theoretical method
# retardences = np.array([[2, 1, 0.5, 0.5, 0.5, 0.5], [2, 2, 0.5, 1.5, 2, 1]])*np.pi




# tiffExample = getFilesOfType(f"{tileOrdner[0]}", ".tiff")
# with TiffFile(f"{tileOrdner[0]}/{tiffExample[0]}") as tif:
#     m, n = np.array(tif.pages[0].asarray()).shape
# for tile in tqdm(tileOrdner):
#     cmw = np.zeros((m, n, 36))
#     for i, file in enumerate(getFilesOfType(f"{tile}", ".tiff")):
#         with TiffFile(f"{tile}/{file}") as tif:
#             cmw[:,:,i] = np.array(tif.pages[0].asarray())
    
