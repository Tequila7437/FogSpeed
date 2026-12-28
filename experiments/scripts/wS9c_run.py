import json
import os
import re
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wS9_common as C
import wS9b_run as B9

SRC_C = {"clp45": ("orig", "capclamp49", "g7"), "clp46": ("g8",), "clr4e7": ("g8ns",)}
CLIENT_C = {
    "clp45": "alpamayo_srv_p20_e2e.sh",
    "clp46": "alpamayo_srv_p46_e2e.sh",
    "clr4e7": "alpamayo_srv_p46_e2e.sh",
}
KEY_C = {"orig": "ORIG", "capclamp49": "CAPCLAMP49", "g7": "G7", "g8": "G8", "g8ns": "G8NS"}
NAME_C = re.compile("^(scene-\\d+)_nl_(clear|S\\d+|LF\\d+)_([FGHJ])_([a-z0-9]+)$")


def fog_v(fog):
    return B9.fog_v(fog)


def check_run(src, arm, sc, fog, r):
    V, fm = fog_v(fog)
    exp = dict(
        mode="nolead_v10",
        start_velo=10.0,
        scene_name=sc,
        max_time=12.0,
        dt=0.1,
        stop_hold=2.0,
        fog_v=V,
        fog_model=None if fog == "clear" else fm,
        fluct=2.0 if fm == "L" else 0.0,
        dehaze="none",
        jpeg=75,
        ctrl="pp",
        a_max=3.0,
        client=CLIENT_C[src],
    )
    sc_ = r.get("scenario", {})
    got = dict(
        mode=sc_.get("mode"),
        start_velo=sc_.get("start_velo"),
        scene_name=sc_.get("scene_name"),
        max_time=r.get("max_time"),
        dt=r.get("dt"),
        stop_hold=r.get("stop_hold"),
        fog_v=r.get("fog_v"),
        fog_model=r.get("fog_model"),
        fluct=r.get("fluct", 0.0),
        dehaze=r.get("dehaze"),
        jpeg=r.get("jpeg"),
        ctrl=r.get("ctrl"),
        a_max=r.get("a_max"),
        client=os.path.basename(str(r.get("client"))),
    )
    bad = {k: (exp[k], got[k]) for k in exp if got[k] != exp[k]}
    if r.get("outcome") in (None, "error", "client_none"):
        bad["outcome"] = r.get("outcome")
    L = r.get("log") or []
    t = np.array([e["t"] for e in L], float)
    k = np.array([e["k"] for e in L])
    if (
        len(t) == 0
        or abs(t[0]) > 1e-09
        or (not np.array_equal(k, np.arange(len(k))))
        or (len(t) > 1 and np.max(np.abs(np.diff(t) - 0.1)) > 1e-06)
    ):
        bad["log"] = "Invalid step sequence or interval"
    return bad


def leader_runs(arms=None, limit=None):
    out, problems = ([], [])
    for src, arms_src in SRC_C.items():
        d = C.HUG / src
        if not d.exists():
            problems.append((src, "Source directory missing"))
            continue
        for name in sorted(os.listdir(d)):
            m = NAME_C.match(name)
            if not m:
                continue
            sc, fog, seed, arm = m.groups()
            if arm not in arms_src or (arms and arm not in arms):
                continue
            p = d / name / "run.json"
            if not p.exists():
                problems.append((name, "Missing run.json"))
                continue
            r = json.load(open(p))
            bad = check_run(src, arm, sc, fog, r)
            if bad:
                problems.append((name, bad))
                continue
            dd = C.load_hug_run(p)
            V, fm = fog_v(fog)
            fin = r.get("final") or {}
            x_end = float(fin.get("x", r["log"][-1]["x"]))
            hit = (
                sc == "scene-0411"
                and r["outcome"] == "collision_background"
                and (B9.HIT411_X[0] <= x_end <= B9.HIT411_X[1])
            )
            meta = dict(
                key=KEY_C[arm],
                arm=arm,
                src=src,
                policy="10B",
                role="N",
                dir=src,
                name=name,
                scene=sc,
                seed=seed,
                fog=fog,
                fog_model=fm,
                V=V,
                t_end=dd["t_end"],
                v_end=dd["v_end"],
                outcome=r["outcome"],
                x_end=x_end,
                hit411=bool(hit),
                n_log=len(r["log"]),
                variant="hold",
            )
            out.append((meta, dd["t"], dd["v"]))
            if hit:
                out.append(
                    (
                        {**meta, "variant": "hit411stop", "name": name + "|hit411stop"},
                        np.append(dd["t"], dd["t"][-1] + 0.05),
                        np.append(dd["v"], 0.0),
                    )
                )
            if limit and len(out) >= limit:
                return (out, problems)
    return (out, problems)
