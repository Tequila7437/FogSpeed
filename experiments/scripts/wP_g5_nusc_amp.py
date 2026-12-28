import math
import sys
from pathlib import Path
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
SIG = 8.0
PAD = 24


def amp(X, J):
    hx = X - gaussian_filter(X, (SIG, SIG, 0))
    hj = J - gaussian_filter(J, (SIG, SIG, 0))
    hx = hx[PAD:-PAD, PAD:-PAD]
    hj = hj[PAD:-PAD, PAD:-PAD]
    hx = hx - hx.mean((0, 1))
    hj = hj - hj.mean((0, 1))
    cov = float((hx * hj).mean())
    vj = float((hj * hj).mean())
    return (max(0.0, cov) / math.sqrt(max(vj, 1e-12)) * 255, cov / max(vj, 1e-12), math.sqrt(vj) * 255)
