import json
import os
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import wS9d_run as D

C, S, B9 = (D.C, D.S, D.B9)
HUG = ROOT / "outputs/w2/hugsim"
FOGS = ("S20", "LF20")
ARMS = ("orig", "g8")
SEED, NB = (20261214, 10000)
LAT = ("collision_background", "off_route")


def load_panda():
    out, bad = ([], [])
    for p in sorted((HUG / "clr4e8").glob("*_nl_*/run.json")):
        m = re.match("^(\\d{3})_nl_(S20|LF20)_([FG])_(orig|g8)$", p.parent.name)
        if not m:
            continue
        sc, fog, seed, arm = m.groups()
        r = json.load(open(p))
        fm = "L" if fog.startswith("LF") else "S"
        exp = dict(
            max_time=12.0,
            dt=0.1,
            stop_hold=2.0,
            fog_v=20.0,
            fog_model=fm,
            fluct=2.0 if fm == "L" else 0.0,
            dehaze="none",
            jpeg=75,
            ctrl="pp",
            a_max=3.0,
        )
        e = {k: r.get(k) for k in exp if r.get(k) != exp[k]}
        s = r["scenario"]
        if s["mode"] != "nolead_v10" or s["start_velo"] != 10.0 or s["scene_name"] != sc:
            e["scenario"] = s
        if os.path.basename(r["client"]) != "alpamayo_srv_p46_e2e.sh":
            e["client"] = r["client"]
        if r["outcome"] in (None, "error", "client_none"):
            e["outcome"] = r["outcome"]
        if [x["k"] for x in r["log"]] != list(range(len(r["log"]))):
            e["log"] = "Invalid step sequence"
        if e:
            bad.append((p.parent.name, e))
            continue
        dd = C.load_hug_run(p)
        out.append(
            (
                dict(
                    key=arm.upper(),
                    arm=arm,
                    src="clr4e8",
                    policy="10B",
                    role="N",
                    dir="clr4e8",
                    name=p.parent.name,
                    scene=sc,
                    seed=seed,
                    fog=fog,
                    fog_model=fm,
                    V=20.0,
                    t_end=dd["t_end"],
                    v_end=dd["v_end"],
                    outcome=r["outcome"],
                    x_end=float((r.get("final") or {}).get("x", r["log"][-1]["x"])),
                    hit411=False,
                    n_log=len(r["log"]),
                    variant="hold",
                ),
                dd["t"],
                dd["v"],
            )
        )
    return (out, bad)


def boot(groups):
    R = np.random.default_rng(SEED)
    ds, ro = (np.zeros(NB), [])
    n = sum((len(G) for G in groups))
    so = np.zeros((NB, 2))
    for G in groups:
        so += G[R.integers(0, len(G), (NB, len(G)))].sum(1)
    so /= n
    ds = so[:, 1] - so[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        ro = so[:, 1] / so[:, 0]
    A = np.vstack(groups)
    m = A.mean(0)
    d = A[:, 1] - A[:, 0]
    k, l = (int((d < 0).sum()), int((d > 0).sum()))
    from math import comb

    p = (
        min(1.0, 2 * sum((comb(k + l, i) for i in range(min(k, l) + 1))) / 2 ** (k + l))
        if k + l
        else 1.0
    )
    return dict(
        n_streets=n,
        baseline=float(m[0]),
        safety_layer=float(m[1]),
        difference=float(m[1] - m[0]),
        difference_ci95=[float(x) for x in np.percentile(ds, [2.5, 97.5])],
        ratio=float(m[1] / m[0]) if m[0] else None,
        ratio_ci95=[float(x) for x in np.nanpercentile(ro, [2.5, 97.5])] if m[0] else None,
        n_lower=k,
        n_higher=l,
        sign_test_p=p,
    )


def state(b):
    lo, hi = b["difference_ci95"]
    return "lower" if hi < 0 else "higher" if lo > 0 else "inconclusive"
