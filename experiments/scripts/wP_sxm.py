import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def rank(z):
    z = np.asarray(z, float)
    r = np.empty(len(z))
    r[np.argsort(z, kind="stable")] = np.arange(len(z))
    return r


def sp(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1]) if len(a) > 2 else float("nan")
