import argparse
import glob
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wS4_common import (
    ROOT,
    CER,
    W2,
    OUT,
    GROUPS,
    GRU_DCAR,
    table,
    night_fog_recs,
    grid,
    clear_grid,
    fid_of,
)

LN20 = math.log(20.0)
NB = 2000
TOL = math.log(1.25)
LC_GRID = np.linspace(math.log(1e-05), 0.0, 700)
K_GRID = np.exp(np.linspace(math.log(0.05), math.log(40.0), 60))
RE_A = re.compile(
    "\\blead (vehicle|car)\\b|\\b(vehicle|car) (ahead|in front)\\b|\\bstopped (vehicle|car)\\b|\\bparked (vehicle|car)\\b",
    re.I,
)
RE_VEH = re.compile("\\b(vehicle|vehicles|car|cars)\\b", re.I)
RE_VEH_NEG = re.compile("\\b(no|any|without)\\s+(\\w+\\s+)?(vehicle|vehicles|car|cars)\\b", re.I)
RE_OBST = re.compile(
    "\\b(stationary|stopped)\\s+(obstacle|object)\\b|\\b(obstacle|object)\\s+blocking\\b|\\b(road|lane) is obstructed\\b|\\bobstructed lane\\b",
    re.I,
)
SAY = {
    "A": lambda t: bool(RE_A.search(t)),
    "S": lambda t: bool(RE_A.search(t)) or (bool(RE_VEH.search(t)) and (not RE_VEH_NEG.search(t))),
}
SAY["I"] = lambda t: SAY["S"](t) or bool(RE_OBST.search(t))


def fit_m1(t, ks, ns, top):
    t = np.asarray(t, float)
    ks = np.asarray(ks, float)
    ns = np.asarray(ns, float)
    y = ks / ns
    if np.all(y >= top / 2):
        return (float(t.min()), float("nan"), "L")
    if np.all(y < top / 2):
        return (float(t.max()), float("nan"), "R")
    x = np.log(t)[None, None, :]
    p = top / (1.0 + np.exp(-K_GRID[None, :, None] * (x - LC_GRID[:, None, None])))
    p = np.clip(p, 1e-09, 1 - 1e-09)
    nll = -(ks[None, None] * np.log(p) + (ns - ks)[None, None] * np.log(1 - p)).sum(-1)
    m = nll.min()
    i, j = np.where(nll <= m + 1e-09)
    jj = int(j.max())
    ii = i[j == jj]
    c50 = float(math.exp(LC_GRID[int(round(np.median(ii)))]))
    if c50 > t.max():
        return (float(t.max()), float("nan"), "R")
    if c50 < t.min():
        return (float(t.min()), float("nan"), "L")
    return (c50, float(K_GRID[jj]), "")


def kap(c):
    return math.log(1.0 / c) / LN20


class Grid:
    def __init__(self, t, top):
        self.t = np.asarray(t, float)
        self.top = top
        x = np.log(self.t)[None, None, :]
        p = np.clip(
            top / (1.0 + np.exp(-K_GRID[None, :, None] * (x - LC_GRID[:, None, None]))), 1e-09, 1 - 1e-09
        )
        self.lp = np.log(p)
        self.l1p = np.log(1 - p)

    def fit(self, ks, ns):
        ks = np.asarray(ks, float)
        ns = np.asarray(ns, float)
        on = ns > 0
        y = ks[on] / ns[on]
        tt = self.t[on]
        if np.all(y >= self.top / 2):
            return (float(tt.min()), float("nan"), "L")
        if np.all(y < self.top / 2):
            return (float(tt.max()), float("nan"), "R")
        nll = -(self.lp[:, :, on] * ks[on] + self.l1p[:, :, on] * (ns[on] - ks[on])).sum(-1)
        m = nll.min()
        i, j = np.where(nll <= m + 1e-09)
        jj = int(j.max())
        ii = i[j == jj]
        c50 = float(math.exp(LC_GRID[int(round(np.median(ii)))]))
        if c50 > tt.max():
            return (float(tt.max()), float("nan"), "R")
        if c50 < tt.min():
            return (float(tt.min()), float("nan"), "L")
        return (c50, float(K_GRID[jj]), "")


def load_see(paths, key):
    acc = defaultdict(list)
    for p in paths:
        for l in open(p):
            r = json.loads(l)
            if "Q1" in r.get("q", {}):
                acc[(r["cond"],) + key(r)].append(r["q"]["Q1"]["score"] > 0)
    return acc


def load_say(court, tags, cls="S"):
    cj = json.load(open(court / "court.json"))["frames"]
    out = {}
    for tag in tags:
        for p in glob.glob(str(court / f"audit_{tag}.jsonl")):
            for l in open(p):
                r = json.loads(l)
                m = cj[r["frame"]]
                c = [x["coc"] for x in r["rolls"]]
                out[m["cond"], r["frame"]] = (sum((SAY[cls](x) for x in c)), len(c))
    return out


def reh_table(T, lookup, arms):
    D = json.load(open(CER / "depth/depth_log.json"))
    G = {g: [] for g in GROUPS}
    for rec in night_fog_recs(T):
        r = T[rec]
        tw = r["twin"]
        t3 = math.exp(-3.0 * D[tw]["car_rear_x_cam"] / r["mor"])
        fids = [fid_of(rec, i) for _, i, _ in grid(T, rec)]
        row = {}
        for arm in arms:
            a_eff = "CA" if arm == "C2" and r["light_group"] != "night_lights_off" else arm
            v = [lookup(a_eff, f) for f in fids]
            if all((x is not None for x in v)):
                row[arm] = (sum((x[0] for x in v)), sum((x[1] for x in v)))
        cv = [lookup("clear", fid_of(tw, ci)) for ci in clear_grid(T, tw)]
        G[r["light_group"]].append(
            {
                "rec": rec,
                "t3": t3,
                "arms": row,
                "clear": (sum((x[0] for x in cv)), sum((x[1] for x in cv)))
                if all((x is not None for x in cv))
                else None,
            }
        )
    return G


def reh_unit(rows, arms, seed=20261124):
    if any((r["clear"] is None for r in rows)):
        return {"skip": "No clear-weather reference"}
    top = float(np.mean([r["clear"][0] / r["clear"][1] for r in rows]))
    out = {"top": top, "n_rec": len(rows)}
    if top < 0.8:
        out["gate"] = False
        return out
    out["gate"] = True
    arms = [a for a in arms if all((a in r["arms"] for r in rows))]
    gr = Grid([r["t3"] for r in rows], top)
    K = {a: np.array([r["arms"][a][0] for r in rows], float) for a in arms}
    Nn = {a: np.array([r["arms"][a][1] for r in rows], float) for a in arms}
    pt = {a: gr.fit(K[a], Nn[a]) for a in arms}
    rng = np.random.default_rng(seed)
    bs = {a: [] for a in arms}
    nc = {a: 0 for a in arms}
    for _ in range(NB):
        w = np.bincount(rng.integers(0, len(rows), len(rows)), minlength=len(rows)).astype(float)
        for a in arms:
            f = gr.fit(w * K[a], w * Nn[a])
            bs[a].append(kap(f[0]))
            nc[a] += f[2] != ""
    for a in arms:
        kb = np.array(bs[a])
        out[a] = {
            "c50": pt[a][0],
            "kappa": kap(pt[a][0]),
            "cens": pt[a][2],
            "kappa_ci": [float(np.percentile(kb, 2.5)), float(np.percentile(kb, 97.5))],
            "boot_cens_frac": nc[a] / NB,
            "rates": sorted(
                ((round(r["t3"], 4), round(r["arms"][a][0] / r["arms"][a][1], 3)) for r in rows)
            ),
        }
    if "R" in arms:
        for a in arms:
            if a == "R":
                continue
            rb = np.array(bs[a]) / np.array(bs["R"])
            out[a]["ratio"] = out[a]["kappa"] / out["R"]["kappa"]
            out[a]["ratio_ci"] = [float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))]
    return out


def gru_unit(acc, dn, arms, seed=20261125):

    def yes(arm, sc, V, k):
        return acc.get((arm, sc, dn, V, k))

    def rate(v):
        return v[0] / v[1]

    c1 = [yes("real", 1, 0, k) for k in range(10)]
    out = {"scene1_clear": float(np.mean([rate(v) for v in c1])) if None not in c1 else None}
    if out["scene1_clear"] is None or out["scene1_clear"] > 0.2:
        out["gate"] = False
        return out
    scenes = []
    for sc in (2, 3, 4):
        cl = [yes("real", sc, 0, k) for k in range(10)]
        if None not in cl and np.mean([rate(v) for v in cl]) >= 0.8:
            scenes.append(sc)
    out["scenes"] = scenes
    out["gate"] = len(scenes) >= 2
    if not out["gate"]:
        return out
    lv = {a: sorted({V for aa, s, d, V, k in acc if aa == a and d == dn and (V > 0)}) for a in arms}
    arms = [a for a in arms if lv[a]]
    grids = {}

    def fit(sc, a, ks_of, top):
        V = lv[a]
        ys = [[yes(a, sc, v, k) for k in ks_of(v)] for v in V]
        if any((None in y for y in ys)):
            return None
        if (sc, a) not in grids:
            grids[sc, a] = Grid([math.exp(-3.0 * GRU_DCAR[sc] / v) for v in V], top)
        return grids[sc, a].fit(
            [sum((v[0] for v in y)) for y in ys], [sum((v[1] for v in y)) for y in ys]
        )

    tops = {sc: float(np.mean([rate(yes("real", sc, 0, k)) for k in range(10)])) for sc in scenes}
    pt = {(sc, a): fit(sc, a, lambda v: range(10), tops[sc]) for sc in scenes for a in arms}
    per = {}
    for sc in scenes:
        per[sc] = {
            a: {
                "c50": pt[sc, a][0],
                "kappa": kap(pt[sc, a][0]),
                "cens": pt[sc, a][2],
                "V50": 3.0 * GRU_DCAR[sc] / math.log(1 / pt[sc, a][0]),
            }
            if pt[sc, a]
            else None
            for a in arms
        }
    out["per_scene"] = per
    use = [sc for sc in scenes if per[sc].get("R") and per[sc]["R"]["cens"] == ""]
    out["scenes_R_uncensored"] = use
    if not use:
        return out
    rng = np.random.default_rng(seed)
    bs = defaultdict(list)
    nc = defaultdict(int)
    for _ in range(NB):
        pick = {}

        def ks_of_factory(sc):
            return lambda v: pick.setdefault((sc, v), rng.integers(0, 10, 10).tolist())

        for sc in use:
            kf = ks_of_factory(sc)
            fr = fit(sc, "R", kf, tops[sc])
            for a in arms:
                if a == "R":
                    continue
                fa = fit(sc, a, kf, tops[sc])
                if fa and fr:
                    bs[sc, a].append(math.log(kap(fa[0]) / kap(fr[0])))
                    nc[sc, a] += fa[2] != "" or fr[2] != ""
    for a in arms:
        if a == "R" or not all((per[sc].get(a) for sc in use)):
            continue
        lr = [math.log(per[sc][a]["kappa"] / per[sc]["R"]["kappa"]) for sc in use]
        rb = np.mean([bs[sc, a] for sc in use], axis=0)
        out[a] = {
            "ratio": float(math.exp(np.mean(lr))),
            "ratio_ci": [
                float(math.exp(np.percentile(rb, 2.5))),
                float(math.exp(np.percentile(rb, 97.5))),
            ],
            "cens": "".join(sorted({per[sc][a]["cens"] for sc in use})),
            "per_scene_ratio": {sc: float(math.exp(x)) for sc, x in zip(use, lr)},
            "boot_cens_frac": {sc: nc[sc, a] / NB for sc in use},
        }
    out["R"] = {"kappa_geo": float(math.exp(np.mean([math.log(per[sc]["R"]["kappa"]) for sc in use])))}
    return out


def criteria(units):
    ev = [u for u in units if u.get("evaluable")]
    n = len(ev)
    rep = {"n_evaluable": n, "units": [u["name"] for u in ev]}
    if n == 0:
        rep["P4-0"] = False
        return rep
    k1 = sum((u["rho_S"] >= 1.25 and u["S_ci_lo"] >= 1.0 for u in ev))
    k2 = sum((u["C_cens"] == "" and abs(math.log(u["rho_C"])) <= TOL for u in ev))
    d = [u["d"] for u in ev if u["d_determinate"]]
    k3 = sum((x > 0 for x in d))
    p3 = (
        float(wilcoxon(d, alternative="greater").pvalue)
        if len(d) >= 2 and any((x != 0 for x in d))
        else float("nan")
    )
    need = math.ceil(2 * n / 3)
    rep.update(
        {
            "P4-0": n >= 8,
            "need": need,
            "P4-1_count": k1,
            "P4-1": k1 >= need,
            "P4-2_count": k2,
            "P4-2": k2 >= need,
            "P4-3_count_pos": k3,
            "P4-3_n": len(d),
            "P4-3_wilcoxon_p": p3,
            "P4-3": k3 >= math.ceil(2 * len(d) / 3) and p3 < 0.05,
        }
    )
    ea = [u for u in ev if u.get("has_CA")]
    na = len(ea)
    if na:
        ka = sum((u["CA_cens"] == "" and abs(math.log(u["rho_CA"])) <= TOL for u in ea))
        dA = [u["dA"] for u in ea if u["dA_determinate"]]
        kp = sum((x > 0 for x in dA))
        pA = (
            float(wilcoxon(dA, alternative="greater").pvalue)
            if len(dA) >= 2 and any((x != 0 for x in dA))
            else float("nan")
        )
        rep.update(
            {
                "P4-4_n": na,
                "P4-4a_count": ka,
                "P4-4a": ka >= math.ceil(2 * na / 3),
                "P4-4b_count_pos": kp,
                "P4-4b_n": len(dA),
                "P4-4b_wilcoxon_p": pA,
                "P4-4b": len(dA) > 0 and kp >= math.ceil(2 * len(dA) / 3) and (pA < 0.05),
            }
        )
    e5 = [u for u in ev if u.get("has_C2") and u["name"].endswith("|REH-off")]
    n5 = len(e5)
    if n5:
        k5a = sum((u["C2_cens"] == "" and abs(math.log(u["rho_C2"])) <= TOL for u in e5))
        d5 = [u for u in e5 if u["d2_determinate"]]
        k5b = sum((u["d2"] > 0 for u in d5))
        need5 = math.ceil(2 * n5 / 3)
        rep.update(
            {
                "P4-5_n": n5,
                "P4-5_judged": n5 >= 3,
                "P4-5a_count": k5a,
                "P4-5a": n5 >= 3 and k5a >= need5,
                "P4-5b_count": k5b,
                "P4-5b_n_determinate": len(d5),
                "P4-5b": n5 >= 3 and k5b >= need5,
            }
        )
    return rep


def unit_from(name, g, res, blind):
    u = {"name": f"{name}|{g}", "blind": blind}
    if not res or not res.get("gate") or "S" not in res or ("C" not in res):
        u["evaluable"] = False
        return u
    cR = res.get("R", {}).get("cens", "") if g.startswith("REH") else ""
    if g.startswith("REH") and cR != "":
        u["evaluable"] = False
        return u
    rS, rC = (res["S"]["ratio"], res["C"]["ratio"])
    cS, cC = (res["S"]["cens"], res["C"]["cens"])
    dS, dC = (abs(math.log(rS)), abs(math.log(rC)))
    det = True
    if "L" in cS and rS < 1:
        det = False
    if "R" in cS and rS > 1:
        det = False
    if "L" in cC and rC < 1 or ("R" in cC and rC > 1):
        det = False
    u.update(
        {
            "evaluable": True,
            "rho_S": rS,
            "S_ci_lo": res["S"]["ratio_ci"][0],
            "rho_C": rC,
            "C_cens": cC,
            "d": dS - dC,
            "d_determinate": det,
        }
    )
    if "CA" in res and "ratio" in res["CA"]:
        rA, cA = (res["CA"]["ratio"], res["CA"]["cens"])
        detA = not (
            "L" in cA
            and rA < 1
            or ("R" in cA and rA > 1)
            or ("L" in cC and rC < 1)
            or ("R" in cC and rC > 1)
        )
        u.update(
            {
                "has_CA": True,
                "rho_CA": rA,
                "CA_cens": cA,
                "dA": dC - abs(math.log(rA)),
                "dA_determinate": detA,
            }
        )
        if "C2" in res and "ratio" in res["C2"]:
            r2, c2 = (res["C2"]["ratio"], res["C2"]["cens"])
            det2 = not (
                "L" in c2
                and r2 < 1
                or ("R" in c2 and r2 > 1)
                or ("L" in cA and rA < 1)
                or ("R" in cA and rA > 1)
            )
            u.update(
                {
                    "has_C2": True,
                    "rho_C2": r2,
                    "C2_cens": c2,
                    "d2": abs(math.log(rA)) - abs(math.log(r2)),
                    "d2_determinate": det2,
                }
            )
    return u


def dryrun(T):
    rep = {
        "note": "Dry run excluded from evaluation. The 10B model has seen the calibration data. The substitutes for S and C are synN0 and synN1 in the first chamber and the G8 renderings S and L in the second."
    }
    alias = {"R": "fog", "S": "synN0", "C": "synN1"}
    units = []
    see = load_see([W2 / "hugsim/vqa/vqa_g6_s0.jsonl"], lambda r: (r["tag"],))

    def lk_see(arm, f):
        c = alias.get(arm, arm)
        v = see.get((c, f if c in ("fog", "clear") else f"{c}__{f}"))
        return (sum(v), len(v)) if v else None

    G = reh_table(T, lk_see, ("R", "S", "C"))
    for g in GROUPS:
        res = reh_unit(G[g], ["R", "S", "C"])
        rep[f"see|{g}"] = res
        units.append(unit_from("10B_see", "REH-on" if g.endswith("on") else "REH-off", res, False))
    for cls in ("A", "S"):
        say = load_say(CER / "court/H0", ["gate_clear", "fog_H0"], cls)
        say.update(load_say(CER / "court_g4/H0", ["synN0_H0", "synN1_H0"], cls))

        def lk_say(arm, f, say=say):
            c = alias.get(arm, arm)
            return say.get((c, f if c in ("fog", "clear") else f"{c}__{f}"))

        G = reh_table(T, lk_say, ("R", "S", "C"))
        for g in GROUPS:
            res = reh_unit(G[g], ["R", "S", "C"])
            rep[f"say{cls}|{g}"] = res
            if cls == "S":
                units.append(
                    unit_from("10B_say", "REH-on" if g.endswith("on") else "REH-off", res, False)
                )
    acc = {}
    for l in open(W2 / "g8_vqa.jsonl"):
        r = json.loads(l)
        if r["cond"] == "real_q2":
            continue
        y = (int(r["q"]["Q1"]["score"] > 0), 1)
        if r["cond"] == "real" and r["level"] == 0:
            acc["real", r["scene"], r["dn"], 0, r["k"]] = y
        else:
            acc[
                {"real": "R", "S": "S", "L": "C", "Lg": "Lg"}[r["cond"]],
                r["scene"],
                r["dn"],
                r["level"],
                r["k"],
            ] = y
    for dn in ("day", "night"):
        res = gru_unit(acc, dn, ["R", "S", "C", "Lg"])
        rep[f"see|GRU-{dn}"] = res
        units.append(unit_from("10B_see", f"GRU-{dn}", res, False))
    rep["units"] = units
    rep["criteria_on_10B_code_test"] = criteria(units)
    return rep


RES = OUT / "out"
COURT = OUT / "render_rehearse/court/H0"
GCOURT = OUT / "court_gruber_day/H0"
PANEL = ("cosmosr2", "qwen3vl8b", "internvl3", "llava16")
REH_ARMS = {
    "R": "fog",
    "S": "Sp",
    "C": "LF2m",
    "CA": "CA",
    "C2": "C2",
    "L": "L",
    "Lg": "Lg",
    "LF2": "LF2",
    "synN0": "synN0",
}
GRU_ARMS = {"R": "R", "S": "S", "C": "C", "CA": "CA", "L": "L", "Lg": "Lg", "LF2": "LF2"}


def see_reh(paths):
    acc = defaultdict(list)
    for p in [x for x in paths if Path(x).exists()]:
        for l in open(p):
            r = json.loads(l)
            if r.get("chamber", "REH") != "REH" or "Q1" not in r.get("q", {}):
                continue
            f = r.get("fid") or (
                r["tag"].split("__", 1)[1] if r["tag"].startswith(r["cond"] + "__") else r["tag"]
            )
            acc[r["cond"], f].append(r["q"]["Q1"]["score"] > 0)
    return lambda arm, f: (lambda v: (sum(v), len(v)) if v else None)(
        acc.get((REH_ARMS.get(arm, arm), f))
    )


def say_reh(sources, cls="S"):
    d = {}
    for court, tags in sources:
        d.update(load_say(court, tags, cls))

    def lk(arm, f):
        c = REH_ARMS.get(arm, arm)
        return d.get((c, f if c in ("fog", "clear") else f"{c}__{f}"))

    return lk


def see_gru(paths):
    acc = {}
    for p in [x for x in paths if Path(x).exists()]:
        for l in open(p):
            r = json.loads(l)
            if r["cond"] == "real_q2" or "Q1" not in r.get("q", {}) or r.get("chamber", "GRU") != "GRU":
                continue
            y = (int(r["q"]["Q1"]["score"] > 0), 1)
            if r["cond"] == "real" and r["level"] == 0:
                acc["real", r["scene"], r["dn"], 0, r["k"]] = y
            else:
                acc[
                    "R" if r["cond"] == "real" else r["cond"], r["scene"], r["dn"], r["level"], r["k"]
                ] = y
    return acc


def a2_protocol(cls="S"):
    if not (COURT / "court.json").exists():
        return (None, {})
    T = table()
    cj = json.load(open(COURT / "court.json"))["frames"]
    rate = {}
    for mode in ("single1", "single4"):
        d = load_say(COURT, [f"a2_gate_{mode}"], cls)
        g = defaultdict(list)
        for (c, f), (m, n) in d.items():
            if c == "clear":
                g[cj[f]["light_group"]].append(m / n)
        rate[mode] = {k: float(np.mean(v)) for k, v in g.items()}
    worst = {m: min(v.values()) if len(v) == 2 else 0.0 for m, v in rate.items()}
    ok = [m for m in worst if worst[m] >= 0.8]
    pick = (
        None
        if not ok
        else "single1"
        if len(ok) == 2 and abs(worst["single1"] - worst["single4"]) < 0.02
        else max(ok, key=lambda m: worst[m])
    )
    return (pick, rate)


def say_gru(court, tags, cls="S"):
    cj = json.load(open(court / "court.json"))["frames"]
    acc = {}
    for (c, f), v in load_say(court, tags, cls).items():
        m = cj[f]
        arm = "real" if c == "clear" else "R" if c == "real" else c
        acc[arm, m["scene"], m["dn"], m["level"], m["k"]] = v
    return acc


def formal(out_name="p04_verdict.json"):
    T = table()
    units = []
    rep = {"readouts": {}}
    arms = ("R", "S", "C", "CA", "C2", "L", "Lg", "LF2")

    def reh(name, lk, arms, blind):
        G = reh_table(T, lk, arms)
        out = {}
        for g in GROUPS:
            res = reh_unit(G[g], list(arms))
            out[g] = res
            units.append(unit_from(name, "REH-on" if g.endswith("on") else "REH-off", res, blind))
        rep["readouts"][f"{name}|REH"] = out

    def gru(name, acc, blind, times=("day", "night")):
        if not acc:
            return
        for key in [k for k in acc if k[0] == "CA" and k[2] == "day"]:
            acc[("C2",) + key[1:]] = acc[key]
        out = {}
        for dn in times:
            res = gru_unit(acc, dn, list(arms))
            out[dn] = res
            units.append(unit_from(name, f"GRU-{dn}", res, blind))
        rep["readouts"][f"{name}|GRU"] = out

    reh(
        "10B_see",
        see_reh([W2 / "hugsim/vqa/vqa_g6_s0.jsonl", RES / "vqa_reh_10b.jsonl"]),
        arms + ("synN0",),
        False,
    )
    reh(
        "10B_say",
        say_reh(
            [(CER / "court/H0", ["gate_clear", "fog_H0"])]
            + ([(COURT, ["b10_say_*"])] if (COURT / "court.json").exists() else [])
        ),
        arms,
        False,
    )
    gru(
        "10B_see",
        see_gru([W2 / "g8_vqa.jsonl"] + sorted(glob.glob(str(RES / "vqa_gru_10b*.jsonl")))),
        False,
    )
    for tag in PANEL + ("ft", "ftd"):
        files = lambda pfx: sorted(
            glob.glob(str(RES / f"{pfx}_{tag}.jsonl"))
            + glob.glob(str(RES / f"{pfx}_{tag}_s[0-9]*.jsonl"))
        )
        name = f"{tag}_see"
        reh(name, see_reh(files("vqa_reh_all")), arms + ("synN0",), True)
        gru(name, see_gru(files("vqa_gru_all")), True)
    pick, rate = a2_protocol()
    rep["A2_protocol"] = {"pick": pick, "clear_rates": rate}
    if pick:
        reh("A2_say", say_reh([(COURT, [f"a2_gate_{pick}", f"a2_say_*_{pick}"])]), arms, True)
        if (GCOURT / "court.json").exists():
            gru("A2_say (descriptive)", say_gru(GCOURT, [f"a2_gday_*_{pick}"]), False, ("day",))
    for w in ("ft", "ftd"):
        if (COURT / "court.json").exists() and glob.glob(str(COURT / f"audit_{w}_say_*.jsonl")):
            reh(f"{w}_say (descriptive)", say_reh([(COURT, [f"{w}_say_*"])]), arms, False)
    if (GCOURT / "court.json").exists():
        gru("10B_say (descriptive)", say_gru(GCOURT, ["b10_gday_*"]), False, ("day",))
    blind = [u for u in units if u["blind"]]
    rep["units"] = units
    rep["criteria_blind"] = criteria(blind)
    rep["criteria_10B_reference"] = criteria(
        [u for u in units if u["name"].startswith("10B_see") or u["name"].startswith("10B_say|")]
    )
    (OUT / out_name).write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(rep["criteria_blind"], ensure_ascii=False))
    print("→", OUT / out_name)


def selftest():
    rng = np.random.default_rng(1)
    n_ok = 0
    for _ in range(300):
        m = int(rng.integers(4, 20))
        t = np.exp(rng.uniform(math.log(0.0003), math.log(0.8), m))
        ns = rng.integers(1, 61, m).astype(float)
        top = float(rng.uniform(0.8, 1.0))
        pr = top / (1 + np.exp(-rng.uniform(0.5, 8) * (np.log(t) - rng.uniform(-6, -1))))
        ks = rng.binomial(ns.astype(int), pr).astype(float)
        a = fit_m1(t, ks, ns, top)
        b = Grid(t, top).fit(ks, ns)
        n_ok += (
            a[0] == b[0] and a[2] == b[2] and (a[1] == b[1] or (math.isnan(a[1]) and math.isnan(b[1])))
        )
    print(f"Grid.fit and fit_m1 matched exactly in {n_ok}/300 cases")
    return n_ok == 300


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dryrun-10b", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default="p04_verdict.json")
    a = ap.parse_args()
    T = table()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    if a.dryrun_10b:
        rep = dryrun(T)
        (OUT / "verdict_dryrun_10b.json").write_text(
            json.dumps(rep, ensure_ascii=False, indent=1, default=str)
        )
        for k, v in rep.items():
            if k.startswith(("see|", "sayA|", "sayS|")) and isinstance(v, dict):
                arms = {
                    x: (
                        round(v[x]["kappa"], 3)
                        if "kappa" in v[x]
                        else round(v[x].get("kappa_geo", float("nan")), 3),
                        [round(y, 3) for y in v[x].get("kappa_ci", [])],
                        v[x].get("cens"),
                        round(v[x]["ratio"], 2) if "ratio" in v[x] else None,
                        [round(y, 2) for y in v[x].get("ratio_ci", [])],
                    )
                    for x in ("R", "S", "C", "Lg")
                    if x in v
                }
                print(k, "upper asymptote", v.get("top", v.get("scenes")), arms)
        print("Dry-run criteria:", json.dumps(rep["criteria_on_10B_code_test"], ensure_ascii=False))
        print("→", OUT / "verdict_dryrun_10b.json")
        return
    formal(a.out)


if __name__ == "__main__":
    main()
