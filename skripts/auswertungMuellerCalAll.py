import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from MuellerSpec import *
from tifffile import imwrite, imread, TiffFile
from tqdm import tqdm
import argparse
import traceback

from scipy.ndimage import convolve

import re

def sortedTiffs(tile_path):
    """Return the .tiff filenames of a folder in a deterministic, natural order (2.tiff before 10.tiff)."""
    files = getFilesOfType(f"{tile_path}", ".tiff")
    return sorted(files, key=lambda f: [int(t) if t.isdigit() else t.lower()
                                        for t in re.split(r"(\d+)", f)])

def green_channel(raw, pattern="RGGB"):
    raw = raw.astype(np.float32)
    h, w = raw.shape

    # Grün-Maske je nach Muster
    mask = np.zeros((h, w), dtype=bool)
    if pattern in ("RGGB", "BGGR"):      # Grün bei (0,1) und (1,0)
        mask[0::2, 1::2] = True
        mask[1::2, 0::2] = True
    else:                                # GRBG, GBRG: Grün bei (0,0) und (1,1)
        mask[0::2, 0::2] = True
        mask[1::2, 1::2] = True

    kernel = np.array([[0, 1, 0],
                       [1, 0, 1],
                       [0, 1, 0]], dtype=np.float32) / 4.0

    interp = convolve(raw * mask, kernel, mode="mirror")
    return np.where(mask, raw, interp)   # echte Grünwerte bleiben unverändert

# def getFilesOfType(pathStr:str, Type:str=".csv"):
#     DateienOfType = [
#         datei for datei in os.listdir(pathStr)
#         if datei.lower().endswith(Type)
#     ]
#     return DateienOfType

# def load_tile(tile_path):
#     tiffExample = getFilesOfType(f"{tile_path}", ".tiff")
#     with TiffFile(f"{tile_path}/{tiffExample[0]}") as tif:
#         m, n = np.array(tif.pages[0].asarray()).shape
#     tileArray = np.zeros((m, n, 36))
#     for i, file in enumerate(getFilesOfType(f"{tile_path}", ".tiff")):
#         with TiffFile(f"{tile_path}/{file}") as tif:
#             tileArray[:,:,i] = np.array(tif.pages[0].asarray())
#     return tileArray



def load_tileMask(tile_path):
    files = sortedTiffs(tile_path)
    print(files)
    with TiffFile(f"{tile_path}/{files[0]}") as tif:
        m, n = tif.pages[0].asarray().shape
    tileArray = np.zeros((m, n, len(files)))
    for i, file in enumerate(files):
        with TiffFile(f"{tile_path}/{file}") as tif:
            tileArray[:, :, i] = tif.pages[0].asarray()
    return tileArray





def getMask(path):
    temp = load_tileMask(f"{path}")
    temp = np.array(temp, dtype=np.float64)
    m, n, o = temp.shape # l,m,n,o = temp.shape
    # evens = np.empty((m, int(n/2), o), dtype=temp.dtype)
    # evens[0::2                                                                                ,:] = temp[0::2, 0::2,:]   # gerade Zeilen: Spalten 0, 2, 4, ...
    # evens[1::2,:] = temp[1::2, 1::2,:]   # ungerade Zeilen: Spalten 1, 3, 5, ...
    odds = np.empty((m, int(n/2), o), dtype=temp.dtype)
    odds[0::2,:] = temp[0::2, 1::2,:]  # 01 03 05 ...
    odds[1::2,:] = temp[1::2, 0::2,:]  # 10 12 14 ...
    mask_ = np.zeros_like(odds, dtype=bool)
    for i in range(o):
        sorted_arr = np.sort(odds[:,:,i].ravel())
        threshold_index = int((sorted_arr.shape[0]*0.6))
        mask_[:,:,i] = odds[:,:,i] >= sorted_arr[threshold_index]*1.2
    # Wenn 50% der Masken den Pixel maskiert haben, wird er akzeptiert
    mask_ = np.array(np.sum(mask_, axis=2) > mask_.shape[-1]/2, dtype=np.bool)
    return mask_


def load_tile(tile_path):
    files = sortedTiffs(tile_path)
    print(files)
    with TiffFile(f"{tile_path}/{files[0]}") as tif:
        m, n = tif.pages[0].asarray().shape
    tileArray = np.zeros((m, n, len(files)))
    for i, file in enumerate(files):
        with TiffFile(f"{tile_path}/{file}") as tif:
            tileArray[:, :, i] = green_channel(tif.pages[0].asarray())
    return tileArray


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
        print(i)
        temp = np.array(load_tile(f"{calibrationDirs[i]}"), dtype=np.float32)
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
    sampleDirs = [p for p in Path(directory).iterdir() if p.is_dir()]
else:
    sampleDirs = [Path(f"{directory}/{args.measurement_inputs}")]


for sample in tqdm(sampleDirs):
    # sample_path = f"./{directory}/{sample}"
    tileOrdner = [p for p in Path(sample).iterdir() if p.is_dir()]
    ergebnis_dir = f"auswertung/{args.session_name}/mueller/ergebnisse/{sample.name}"
    for directory in tqdm(tileOrdner):
        SRes = load_tile(directory)
        m, n, o = SRes.shape
        MuellerReconst = reconstMueller(A, SRes, W)
        ### TEST
        i, j = 100, 101   # Pixel im dunklen Bereich
        print(SRes[i, j, :])
        print(MuellerReconst.reshape(m, n, 4, 4)[i, j])
        ### TEST
        try:
            retardierung, orientierung, diattenuation, diattenAngle = differentialDecompositionFull(MuellerReconst)
            retardierung = retardierung.reshape((m, n))
            orientierung = np.abs(orientierung.reshape((m, n)))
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
            traceback.print_exc()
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
            traceback.print_exc()
            print(f"Polare zerlegung nicht geglückt: {e}")
        RecImage = MuellerReconst.reshape(m, n, 4, 4)
        RecImage = RecImage.transpose(2, 0, 3, 1)
        RecImage = RecImage.reshape(4*m, 4*n)
        Res_path = Path(f"{ergebnis_dir}")
        Res_path.mkdir(parents=True, exist_ok=True)
        imwrite(f"{ergebnis_dir}/{directory.name}_MuellerMatrix.tiff", RecImage.astype(np.float32), compression=None)


for k in range(4):
    Sk = load_tile(calibrationDirs[k])                 # (m, n, 36)
    Mk = reconstMueller(A, Sk, W)                      # (m*n, 4, 4)
    Mk = Mk / Mk[:, :1, :1]
    ref = Proben[k] / Proben[k][0, 0]
    print(calibrationDirs[k].name)
    print("Median-Abweichung:\n", np.round(np.median(Mk, axis=0) - ref, 3))
    print("Streuung über Pixel:\n", np.round(Mk.std(axis=0), 3))

print("cond(kron(A,W.T)) =", np.linalg.cond(np.kron(A, W.T)))
print("SV von B0:", np.linalg.svd(calibrationData[0], compute_uv=False))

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

