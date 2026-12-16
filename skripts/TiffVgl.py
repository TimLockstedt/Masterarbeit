import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import random
from tqdm import tqdm
import os
from lmfit.models import Model
from lmfit.model import save_modelresult, load_modelresult
from tifffile import imwrite, imread, TiffFile


def getFilesOfType(pathStr:str, Type:str=".csv"):
    DateienOfType = [
        datei for datei in os.listdir(pathStr)
        if datei.lower().endswith(Type)
    ]
    return DateienOfType

def load_tile(tile_path):
	tiffExample = getFilesOfType(f"{tile_path}", ".tiff")
	# tiffExample = sorted(tiffExample, key=lambda x: int(x.split(".")[0]))
	with TiffFile(f"{tile_path}/{tiffExample[0]}") as tif:
		m, n = np.array(tif.pages[0].asarray()).shape
	tileArray = np.zeros((m, n, len(tiffExample)))
	for i, file in enumerate(getFilesOfType(f"{tile_path}", ".tiff")):
		with TiffFile(f"{tile_path}/{file}") as tif:
			tileArray[:,:,i] = np.array(tif.pages[0].asarray())
	return tileArray


local = "./auswertung/Run4/mueller/calibration/EV/vgl"
# orig = "./auswertung/Run4/mueller/calibration/EV/vgl/0_Orig.tiff" # /0.tiff

array = load_tile(local)
m,n,o = array.shape
print(m*n-np.sum(np.isclose(array[:,:,0], array[:,:,1])))
print(m*n-np.sum(array[:,:,0] == array[:,:,1]))
