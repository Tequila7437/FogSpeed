import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from wP_x1_verdict import fit_pts, sig, auc

VS = (20, 40, 80)


def kappa(c):
    return math.log(1.0 / c) / math.log(20.0) if c and c > 0 and math.isfinite(c) else float("nan")


def table(P, lead_s, fa, conds):
    out = []
    for x in lead_s:
        h0 = max(0.0, (P[x["f"], "clear"] - fa["clear"]) / max(1 - fa["clear"], 1e-09))
        row = {"scene": x["scene"], "e": h0 >= 0.5, "d": x["d_obj"], "f": x["f"], "R": {}}
        for c in conds:
            if c == "clear":
                continue
            h = max(0.0, (P[x["f"], c] - fa[c]) / max(1 - fa[c], 1e-09))
            row["R"][c] = min(1.0, h / h0) if h0 > 0 else 0.0
        out.append(row)
    return out


def c50_of(rows, fam):
    cs = [(f"fog{fam}_v{V}", V) for V in VS]
    if not rows:
        return float("nan")
    t = [math.exp(-3.912 * r["d"] / V) for r in rows for c, V in cs]
    y = [r["R"][c] for r in rows for c, V in cs]
    return fit_pts(t, y)[0]


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else None
