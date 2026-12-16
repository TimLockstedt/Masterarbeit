import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from MuellerLib import *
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


ROOT = Path(__file__).resolve()

parser = argparse.ArgumentParser()
parser.add_argument("-m", "--measurement-inputs", type=Path, required=True, help="filename in the measurement directory, \"all\" for processing all Directories within the measurement directory")
parser.add_argument("-s", "--session-name", type=Path, required=True, help="Filename of the session within the auswertung directory")
parser.add_argument("--scraps", type=int, nargs='?', default=False, help="only creates scrap images")
parser.add_argument("-etc","--expTimeCal", type=int, nargs='?', default=10, help="Exposuretime of Calibration measurements")
parser.add_argument("-etm","--expTimeMeasurement", type=int, nargs='?', default=10, help="Exposuretime of measurements")
parser.add_argument("-c", "--calibrated", action="store_true", help="if -c is provided no new Calibration will take place")
args = parser.parse_args()

calibrationPath = f"./auswertung/{args.session_name}/mueller/calibration/EV/"

print(f"Es werden {np.sum(maskPixel)} Pixel bei der Calibration ausgeschlossen!")
calibrationDirs = sorted([p for p in Path(calibrationPath).iterdir() if p.is_dir()],
                        key=lambda p: p.name.lower())
calibrationData = np.zeros((4,36))
print(f"Calibrations ordner Reihenfolge: {[direc.name for direc in calibrationDirs]}")

maskDataPath = f"./auswertung/{args.session_name}/mueller/calibration/deadPixel"
maskPixel = getMask(maskDataPath)
def load_tile(tile_path):
    files = sortedTiffs(tile_path)
    print(files)
    with TiffFile(f"{tile_path}/{files[0]}") as tif:
        m, n = tif.pages[0].asarray().shape
    tileArray = np.zeros((m, n, len(files)))
    for i, file in enumerate(files):
        with TiffFile(f"{tile_path}/{file}") as tif:
            tileArray[:, :, i] = green_channel(tif.pages[0].asarray())


    m, n, o = tileArray.shape # l,m,n,o = tileArray.shape
    odds = np.empty((m, int(n/2), o), dtype=tileArray.dtype)
    odds[0::2,:] = tileArray[0::2, 1::2,:]  # 01 03 05 ...
    odds[1::2,:] = tileArray[1::2, 0::2,:]  # 10 12 14 ...
    odds[maskPixel, :] = np.nan
    means = np.nanmean(odds.reshape(-1, 36), axis=0, dtype=np.float32)# means # np.mean(odds.reshape(-1, 36), axis=0)
    odds[maskPixel, :] = means
    if str(tile_path) == f"{calibrationDirs[0]}":
        df = fit_all(odds, n_samples=10000, out_prefix="gauss_fits")
    # print(str(tile_path) == f"{calibrationDirs[0]}", tile_path, calibrationDirs[0])
    d = np.load("gauss_fits.npz")
    params = d["params"]
    H, W = odds.shape[:2]
    yy, xx = np.mgrid[:H, :W]

    corrected = np.empty(odds.shape, dtype=np.float32)   # ~1,15 GB; alternativ pro Bild speichern

    for i, p in tqdm(enumerate(params), desc="Gaussebnung"):
        A, x0, y0, sx, sy, th, off = p
        model = gauss2d(p, xx, yy)
        residual = odds[:, :, i] - model
        corrected[:, :, i] = residual + (A + off)       # Peak-Niveau bleibt erhalten
    return corrected


for i in tqdm(range(4)):
    temp = np.array(load_tile(f"{calibrationDirs[i]}"), dtype=np.float32)
    files = sortedTiffs(f"{calibrationDirs[i]}")
    calibrationPathGauss = Path(f"./auswertung/{args.session_name}/mueller/calibration/EV_Gauss/Probe{i}")
    calibrationPathGauss.mkdir(parents=True, exist_ok=True)
    for index, filename in tqdm(enumerate(files),desc="Bilder Abspeichern"):
        imwrite(f"{calibrationPathGauss}/{filename}.tiff", temp[:,:,index].astype(np.float32), compression=None)


directory = f"auswertung/{args.session_name}/mueller/raw"
if args.measurement_inputs == Path("all"):
    sampleDirs = [p for p in Path(directory).iterdir() if p.is_dir()]
else:
    sampleDirs = [Path(f"{directory}/{args.measurement_inputs}")]


for sample in tqdm(sampleDirs):
    # sample_path = f"./{directory}/{sample}"
    tileOrdner = [p for p in Path(sample).iterdir() if p.is_dir()]
    for direc in tqdm(tileOrdner):
        SRes = load_tile(direc)
        files = sortedTiffs(direc)
        measurementCorrectedPath = Path(f"{directory}/{args.measurement_inputs}_gauss/{Path(direc).name}")
        measurementCorrectedPath.mkdir(parents=True, exist_ok=True)
        for index, filename in tqdm(enumerate(files),desc="Bilder Abspeichern"):
            imwrite(f"{measurementCorrectedPath}/{filename}", SRes[:,:,index].astype(np.float32), compression=None)
