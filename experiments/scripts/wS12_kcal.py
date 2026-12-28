import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wS4_common import GRU_DEP

EM, DEP = ({}, {})


def depth(sc):
    if sc not in DEP:
        DEP[sc] = np.load(GRU_DEP / f"scene{sc}.npz")["arr_0"].astype(np.float64)
    return DEP[sc]


def rd8(p):
    return np.asarray(Image.open(p).convert("RGB"))


def band(img):
    l = img.astype(np.float64).mean(2)
    return gaussian_filter(l, 2) - gaussian_filter(l, 16)


def slope(a, b, m):
    x = b[m]
    y = a[m]
    return float((x * y).sum() / max((x * x).sum(), 1e-12))
