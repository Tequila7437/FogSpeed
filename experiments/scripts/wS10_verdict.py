import argparse
import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wS4_common import ROOT, CER, W2, OUT as P04, GRU_DCAR, table
from wS4_verdict import (
    Grid,
    kap,
    NB,
    TOL,
    reh_table,
    reh_unit,
    see_reh,
    say_reh,
    see_gru,
    unit_from,
    PANEL,
)
from wS10_common import prereg_gate

OUT10 = ROOT / "outputs/p10_prep"
RES4 = P04 / "out"
RES10 = OUT10 / "out"
COURT4 = P04 / "render_rehearse/court/H0"
COURT10 = OUT10 / "render_rehearse/court/H0"
P04_ARMS = ("R", "S", "C", "CA", "C2", "L", "Lg", "LF2")
NEW_REH = ("H1p", "H1s", "H1l", "H1v", "H2e", "H2a", "H12")
NEW_GRU = ("H2e", "H4r")
CRIT = {
    "P10-1": ("REH-on", "H1p", "CA"),
    "P10-2": ("GRU-night", "H2e", "C"),
    "P10-3": ("REH-on", "H2e", "CA"),
    "P10-3s": ("REH-on", "H2a", "CA"),
}
REPORT = {
    "H1s": ("REH-on", "CA"),
    "H1l": ("REH-on", "CA"),
    "H1v": ("REH-on", "CA"),
    "H12": ("REH-on", "CA"),
    "H4r": ("GRU-night", "C"),
    "H2e|S": ("GRU-night", "S"),
}


def gru_unit10(acc, dn, arms4, arms_new, seed=20261125):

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
    allarms = list(arms4) + [a for a in arms_new if a not in arms4]
    lv = {a: sorted({V for aa, s, d, V, k in acc if aa == a and d == dn and (V > 0)}) for a in allarms}
    arms = [a for a in arms4 if lv[a]]
    new = [a for a in arms_new if lv[a]]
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
    pt = {(sc, a): fit(sc, a, lambda v: range(10), tops[sc]) for sc in scenes for a in arms + new}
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
            for a in arms + new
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
            for a in new:
                fa = fit(sc, a, lambda v, sc=sc: pick[sc, v], tops[sc])
                if fa and fr:
                    bs[sc, a].append(math.log(kap(fa[0]) / kap(fr[0])))
                    nc[sc, a] += fa[2] != "" or fr[2] != ""
    for a in arms + new:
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


def det(r, c):
    return not ("L" in c and r < 1 or ("R" in c and r > 1))


def unit10(name, g, res, blind):
    u = unit_from(name, g, res, blind)
    if not u.get("evaluable"):
        return u
    comps = ("S", "C") if g.startswith("GRU") else ("CA", "C", "S")
    for X in NEW_GRU if g.startswith("GRU") else NEW_REH:
        if X in res and "ratio" in res[X]:
            rX, cX = (res[X]["ratio"], res[X]["cens"])
            u[X] = {
                "rho": rX,
                "cens": cX,
                "ci": res[X].get("ratio_ci"),
                "match": cX == "" and abs(math.log(rX)) <= TOL,
                "per_scene_ratio": res[X].get("per_scene_ratio"),
            }
            for cp in comps:
                if cp in res and "ratio" in res[cp]:
                    rc, cc = (res[cp]["ratio"], res[cp]["cens"])
                    u[X][f"d_vs_{cp}"] = abs(math.log(rc)) - abs(math.log(rX))
                    u[X][f"d_vs_{cp}_det"] = det(rX, cX) and det(rc, cc)
                    u[X][f"rho_{cp}"] = rc
    return u


def criteria10(units):
    rep = {}
    for key, (grp, X, comp) in CRIT.items():
        ev = [u for u in units if u.get("evaluable") and u["name"].endswith("|" + grp) and (X in u)]
        n = len(ev)
        need = math.ceil(2 * n / 3) if n else 0
        ka = sum((u[X]["match"] for u in ev))
        kb = sum((u[X][f"d_vs_{comp}_det"] and u[X][f"d_vs_{comp}"] > 0 for u in ev))
        rep[key] = {
            "group": grp,
            "arm": X,
            "comparator": comp,
            "n": n,
            "judged": n >= 3,
            "need": need,
            "a_count": ka,
            "a": n >= 3 and ka >= need,
            "b_count": kb,
            "b": n >= 3 and kb >= need,
            "units": {
                u["name"]: {
                    "rho": round(u[X]["rho"], 4),
                    "cens": u[X]["cens"],
                    f"rho_{comp}": round(u[X][f"rho_{comp}"], 4),
                    "d": round(u[X][f"d_vs_{comp}"], 4),
                    "d_det": u[X][f"d_vs_{comp}_det"],
                }
                for u in ev
            },
        }
    rr = {}
    for key, (grp, comp) in REPORT.items():
        X = key.split("|")[0]
        ev = [u for u in units if u.get("evaluable") and u["name"].endswith("|" + grp) and (X in u)]
        rr[key] = {
            "group": grp,
            "arm": X,
            "comparator": comp,
            "n": len(ev),
            "within_25pct": sum((u[X]["match"] for u in ev)),
            "closer_than_comparator": sum(
                (u[X][f"d_vs_{comp}_det"] and u[X][f"d_vs_{comp}"] > 0 for u in ev)
            ),
            "units": {
                u["name"]: {
                    "rho": round(u[X]["rho"], 4),
                    "cens": u[X]["cens"],
                    "ci": u[X]["ci"],
                    "per_scene_ratio": u[X]["per_scene_ratio"],
                }
                for u in ev
            },
        }
    rep["report_only"] = rr
    rh = [
        u
        for u in units
        if u.get("evaluable")
        and u["name"].endswith("|REH-on")
        and all((a in u for a in ("H1s", "H1p", "H1l")))
    ]
    rep["H1_dose_order"] = {
        "n": len(rh),
        "monotone_count": sum((u["H1s"]["rho"] >= u["H1p"]["rho"] >= u["H1l"]["rho"] for u in rh)),
    }
    return rep


def files(pattern):
    return sorted(glob.glob(str(pattern)))


def formal(out_name, pathtest=False):
    T = table()
    units = []
    rep = {"readouts": {}}
    arms_reh = P04_ARMS + NEW_REH

    def reh(name, lk, blind, extra=()):
        G = reh_table(T, lk, arms_reh + tuple(extra))
        out = {}
        for g in ("night_lights_on", "night_lights_off"):
            res = reh_unit(G[g], list(arms_reh + tuple(extra)))
            out[g] = res
            units.append(unit10(name, "REH-on" if g.endswith("on") else "REH-off", res, blind))
        rep["readouts"][f"{name}|REH"] = out

    def gru(name, acc, blind, times=("day", "night")):
        if not acc:
            return
        for key in [k for k in acc if k[0] == "CA" and k[2] == "day"]:
            acc[("C2",) + key[1:]] = acc[key]
        out = {}
        for dn in times:
            res = gru_unit10(acc, dn, P04_ARMS, NEW_GRU)
            out[dn] = res
            units.append(unit10(name, f"GRU-{dn}", res, blind))
        rep["readouts"][f"{name}|GRU"] = out

    reh(
        "10B_see",
        see_reh(
            [W2 / "hugsim/vqa/vqa_g6_s0.jsonl", RES4 / "vqa_reh_10b.jsonl", RES10 / "vqa_p10_b10.jsonl"]
        ),
        False,
        ("synN0",),
    )
    reh(
        "10B_say",
        say_reh(
            [(CER / "court/H0", ["gate_clear", "fog_H0"]), (COURT4, ["b10_say_*"])]
            + ([(COURT10, ["b10_p10_*"])] if (COURT10 / "court.json").exists() else [])
        ),
        False,
    )
    gru(
        "10B_see",
        see_gru(
            [W2 / "g8_vqa.jsonl"] + files(RES4 / "vqa_gru_10b*.jsonl") + [RES10 / "vqa_p10_b10.jsonl"]
        ),
        False,
    )
    for tag in PANEL + ("ft", "ftd"):
        f4 = lambda pfx: files(RES4 / f"{pfx}_{tag}.jsonl") + files(RES4 / f"{pfx}_{tag}_s[0-9]*.jsonl")
        name = f"{tag}_see"
        reh(name, see_reh(f4("vqa_reh_all") + [RES10 / f"vqa_p10_{tag}.jsonl"]), True, ("synN0",))
        gru(name, see_gru(f4("vqa_gru_all") + [RES10 / f"vqa_p10_{tag}.jsonl"]), True)
    reh(
        "A2_say",
        say_reh(
            [(COURT4, ["a2_gate_single1", "a2_say_*_single1"])]
            + ([(COURT10, ["a2_p10_*_single1"])] if (COURT10 / "court.json").exists() else [])
        ),
        True,
    )
    blind = [u for u in units if u["blind"]]
    rep["units"] = units
    rep["criteria_blind"] = criteria10(blind)
    rep["criteria_10B_reference"] = criteria10([u for u in units if u["name"].startswith("10B_")])
    if pathtest:
        rep["pathtest_vs_p04"] = compare_p04(units, rep)
    (OUT10 / out_name).write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(rep["criteria_blind"], ensure_ascii=False)[:3000])
    if pathtest:
        print(json.dumps(rep["pathtest_vs_p04"], ensure_ascii=False))
    print("→", OUT10 / out_name)


def compare_p04(units, rep):
    p4 = json.load(open(P04 / "p04_verdict.json"))
    u4 = {u["name"]: u for u in p4["units"]}
    diff = []
    n = 0
    for u in units:
        if u["name"] not in u4:
            continue
        a = u4[u["name"]]
        for k in (
            "evaluable",
            "rho_S",
            "S_ci_lo",
            "rho_C",
            "C_cens",
            "d",
            "rho_CA",
            "CA_cens",
            "dA",
            "rho_C2",
            "d2",
        ):
            if k in a or k in u:
                n += 1
                if a.get(k) != u.get(k):
                    diff.append((u["name"], k, a.get(k), u.get(k)))
    for nm, res in rep["readouts"].items():
        if not nm.endswith("|GRU") or nm not in p4["readouts"]:
            continue
        for dn, r in res.items():
            r4 = p4["readouts"][nm].get(dn, {})
            for arm in P04_ARMS:
                if arm in r and arm in r4 and isinstance(r[arm], dict) and ("ratio_ci" in r[arm]):
                    for k in ("ratio", "ratio_ci", "cens", "boot_cens_frac"):
                        n += 1
                        x, y = (r[arm][k], r4[arm][k])
                        if k == "boot_cens_frac":
                            x = {str(kk): vv for kk, vv in x.items()}
                        if x != y:
                            diff.append((nm, dn, arm, k, y, x))
    return {
        "n_compared": n,
        "n_diff": len(diff),
        "diff_examples": diff[:10],
        "PATHTEST_OK": len(diff) == 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pathtest", action="store_true")
    ap.add_argument("--prereg", default="")
    ap.add_argument("--out", default="p10_verdict.json")
    a = ap.parse_args()
    if a.pathtest:
        formal("verdict_pathtest.json", pathtest=True)
    else:
        prereg_gate(a.prereg)
        formal(a.out)


if __name__ == "__main__":
    main()
