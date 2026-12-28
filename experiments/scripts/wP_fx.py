import json
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "outputs/w2"
sys.path.insert(0, str(ROOT / "scripts"))
import wP_tm_diag as DG

s48 = lambda v: float(DG.pad81(np.asarray(v))[40:81].mean())


def runs_any(sub, tag, fogs=("S40", "S20")):
    out = []
    d = W / "hugsim" / sub
    if not d.exists():
        return out
    for p in sorted(d.iterdir()):
        m = re.match(f"^(.+)_nl_({'|'.join(fogs)})_{tag}(\\d\\d)$", p.name)
        if not m or not (p / "run.json").exists():
            continue
        L = json.load(open(p / "run.json"))["log"]
        out.append(
            {
                "run": p.name,
                "scene": m.group(1),
                "fog": m.group(2),
                "r": int(m.group(3)),
                "v": np.array([e["v"] for e in L]),
                "outcome": json.load(open(p / "run.json")).get("outcome"),
            }
        )
    return out
