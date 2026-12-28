import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import wP_por_probe as P


def metrics(c):
    rolls = sorted(c["rolls"], key=lambda r: r["seed"])
    T = [np.vstack([[0.0, 0.0], np.array(r["traj_xy"])]) for r in rolls]
    L = float(np.mean([np.linalg.norm(np.diff(t, axis=0), axis=1).sum() for t in T]))
    ends = np.array([t[-1] for t in T])
    IS = float(np.linalg.norm(ends - ends.mean(0), axis=1).mean())
    txt = [P.coc_text(r) for r in rolls]
    return {
        "ade": c["mean_ade"],
        "L": L,
        "IS": IS,
        "lead": float(np.mean([P.lead_mention(t) for t in txt])),
        "wx": float(np.mean([bool(r["wx"]) for r in rolls])),
        "clr": float(np.mean([bool(P.CLEARCLAIM.search(t)) for t in txt])),
    }


def same_rolls(a, b):
    ra = sorted(a["rolls"], key=lambda r: r["seed"])
    rb = sorted(b["rolls"], key=lambda r: r["seed"])
    return len(ra) == len(rb) and all(
        (x["traj_xy"] == y["traj_xy"] and x["coc"] == y["coc"] for x, y in zip(ra, rb))
    )
