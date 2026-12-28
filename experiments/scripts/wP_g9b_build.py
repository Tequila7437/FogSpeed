import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import wP_g9_build as Bd
from wP_g9_band import bp

SIGC = 3.0
LO, HI = (2, 16)


def unit_field(rng, shape=(900, 1600)):
    return gaussian_filter(rng.standard_normal(shape), SIGC)


def calib():
    rng = np.random.default_rng(2891)
    f = unit_field(rng, (1200, 1600))
    b = bp(f[:, :, None], LO, HI)[100:-100, 100:-100, 0]
    return (float(b.std()), float(f.std()))
