import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def pad81(v):
    v = np.asarray(v, float)
    return np.concatenate([v, np.full(max(0, 81 - len(v)), v[-1] if v[-1] > 0.5 else 0.0)])[:81]
