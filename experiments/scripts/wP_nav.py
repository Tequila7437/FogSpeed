import sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
TH = np.radians(20.0)


def departed(sc, L):
    y = [e["yaw"] for e in L]
    return bool(min(y) < -TH) if sc == "scene-0138" else bool(max(y) > TH)


def mcnemar(a, b):
    n10 = int(np.sum(np.asarray(b) & ~np.asarray(a)))
    n01 = int(np.sum(np.asarray(a) & ~np.asarray(b)))
    n = n10 + n01
    return (n10, n01, float(binomtest(n10, n, 0.5).pvalue) if n > 0 else 1.0)
