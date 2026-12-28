import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
W = ROOT / "outputs/w2"
CAR = "2024_07_05_16_13_43"
WALL = 3.5


def path_fn(sc):
    J = json.load(open(W / f"hugsim/clfx/{sc}_nl_clear_A_hc/run.json"))
    P = np.array([[e["x"], e["y"]] for e in J["log"]])
    xm = P[:, 0].max()
    m = P[:, 0] >= xm - 10
    slope = np.polyfit(P[m, 0], P[m, 1], 1)[0]
    return (
        lambda X: (
            float(np.interp(X, P[:, 0], P[:, 1]))
            if X <= xm
            else float(np.interp(xm, P[:, 0], P[:, 1]) + slope * (X - xm))
        ),
        xm,
        slope,
    )
