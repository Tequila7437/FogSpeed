import argparse
import glob
import json
import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wS4_common import ROOT, W2, OUT as P04
from wS4_verdict import TOL, see_gru, unit_from, PANEL
from wS10_verdict import gru_unit10, det, compare_p04
from wS12_render_arms import prereg_gate

OUT12 = ROOT / "outputs/p12_prep"
RES4 = P04 / "out"
RES12 = OUT12 / "out"
P04_ARMS = ("R", "S", "C", "CA", "C2", "L", "Lg", "LF2")
NEW12 = ("PNA", "KA", "KA0", "PN2", "PN2a", "PN2a0")
CRIT = {
    "P12-1": ("GRU-night", "PN2", "C2"),
    "P12-2": ("GRU-day", "KA", "CA"),
    "P12-3": ("GRU-night", "PN2a", "PN2"),
}
OVER = {"P12-4-day": ("GRU-day", "KA0", "KA"), "P12-4-night": ("GRU-night", "PN2a0", "PN2a")}
REPORT = {
    "PNA|CA": ("GRU-day", "PNA", "CA"),
    "KA|S": ("GRU-day", "KA", "S"),
    "KA|C": ("GRU-day", "KA", "C"),
    "PN2|S": ("GRU-night", "PN2", "S"),
    "PN2a|C2": ("GRU-night", "PN2a", "C2"),
    "KA0|CA": ("GRU-day", "KA0", "CA"),
    "PN2a0|C2": ("GRU-night", "PN2a0", "C2"),
}


def files(pattern):
    return sorted(glob.glob(str(pattern)))


def unit12(name, g, res, blind):
    u = unit_from(name, g, res, blind)
    if not u.get("evaluable"):
        return u
    for X in NEW12:
        if X in res and "ratio" in res[X]:
            rX, cX = (res[X]["ratio"], res[X]["cens"])
            u[X] = {
                "rho": rX,
                "cens": cX,
                "ci": res[X].get("ratio_ci"),
                "match": cX == "" and abs(math.log(rX)) <= TOL,
                "per_scene_ratio": res[X].get("per_scene_ratio"),
            }
            for cp in ("S", "C", "CA", "C2") + NEW12:
                if cp != X and cp in res and ("ratio" in res[cp]):
                    rc, cc = (res[cp]["ratio"], res[cp]["cens"])
                    u[X][f"d_vs_{cp}"] = abs(math.log(rc)) - abs(math.log(rX))
                    u[X][f"d_vs_{cp}_det"] = det(rX, cX) and det(rc, cc)
                    u[X][f"rho_{cp}"] = rc
    return u


def criteria12(units):
    rep = {}
    for key, (grp, X, comp) in CRIT.items():
        ev = [
            u
            for u in units
            if u.get("evaluable")
            and u["name"].endswith("|" + grp)
            and (X in u)
            and (f"d_vs_{comp}" in u[X])
        ]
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
                    "ci": u[X]["ci"],
                    f"rho_{comp}": round(u[X][f"rho_{comp}"], 4),
                    "d": round(u[X][f"d_vs_{comp}"], 4),
                    "d_det": u[X][f"d_vs_{comp}_det"],
                    "per_scene_ratio": u[X]["per_scene_ratio"],
                }
                for u in ev
            },
        }
    for key, (grp, X0, X) in OVER.items():
        ev = [u for u in units if u.get("evaluable") and u["name"].endswith("|" + grp) and (X0 in u)]
        n = len(ev)
        need = math.ceil(2 * n / 3) if n else 0
        over = [
            u
            for u in ev
            if u[X0]["rho"] >= 1.25
            and u[X0]["ci"]
            and (u[X0]["ci"][0] >= 1.0)
            and det(u[X0]["rho"], u[X0]["cens"])
        ]
        pair = [u for u in ev if X in u and u[X0]["rho"] > u[X]["rho"]]
        rep[key] = {
            "group": grp,
            "arm": X0,
            "with_fluct": X,
            "n": n,
            "judged": n >= 3,
            "need": need,
            "a_count": len(over),
            "a": n >= 3 and len(over) >= need,
            "b_count_report": len(pair),
            "units": {
                u["name"]: {
                    "rho": round(u[X0]["rho"], 4),
                    "ci": u[X0]["ci"],
                    "cens": u[X0]["cens"],
                    "rho_with_fluct": round(u[X]["rho"], 4) if X in u else None,
                }
                for u in ev
            },
        }
    rr = {}
    for key, (grp, X, comp) in REPORT.items():
        ev = [
            u
            for u in units
            if u.get("evaluable")
            and u["name"].endswith("|" + grp)
            and (X in u)
            and (f"d_vs_{comp}" in u[X])
        ]
        rr[key] = {
            "n": len(ev),
            "within_25pct": sum((u[X]["match"] for u in ev)),
            "closer_than_comparator": sum(
                (u[X][f"d_vs_{comp}_det"] and u[X][f"d_vs_{comp}"] > 0 for u in ev)
            ),
            "units": {
                u["name"]: {
                    "rho": round(u[X]["rho"], 4),
                    "cens": u[X]["cens"],
                    f"rho_{comp}": round(u[X][f"rho_{comp}"], 4),
                }
                for u in ev
            },
        }
    rep["report_only"] = rr
    return rep


def formal(out_name, pathtest=False):
    units = []
    rep = {"readouts": {}}

    def gru(name, acc, blind):
        if not acc:
            return
        for key in [k for k in acc if k[0] == "CA" and k[2] == "day"]:
            acc[("C2",) + key[1:]] = acc[key]
        out = {}
        for dn in ("day", "night"):
            res = gru_unit10(acc, dn, P04_ARMS, NEW12)
            out[dn] = res
            units.append(unit12(name, f"GRU-{dn}", res, blind))
        rep["readouts"][f"{name}|GRU"] = out

    gru(
        "10B_see",
        see_gru(
            [W2 / "g8_vqa.jsonl"] + files(RES4 / "vqa_gru_10b*.jsonl") + [RES12 / "vqa_p12_b10.jsonl"]
        ),
        False,
    )
    for tag in PANEL + ("ft", "ftd"):
        f4 = files(RES4 / f"vqa_gru_all_{tag}.jsonl") + files(RES4 / f"vqa_gru_all_{tag}_s[0-9]*.jsonl")
        gru(f"{tag}_see", see_gru(f4 + [RES12 / f"vqa_p12_{tag}.jsonl"]), True)
    blind = [u for u in units if u["blind"]]
    rep["units"] = units
    rep["criteria_blind"] = criteria12(blind)
    rep["criteria_10B_reference"] = criteria12([u for u in units if u["name"].startswith("10B_")])
    if pathtest:
        rep["pathtest_vs_p04"] = compare_p04(units, rep)
    OUT12.mkdir(parents=True, exist_ok=True)
    (OUT12 / out_name).write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(rep["criteria_blind"], ensure_ascii=False)[:3000])
    if pathtest:
        print(json.dumps(rep["pathtest_vs_p04"], ensure_ascii=False))
    print("→", OUT12 / out_name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pathtest", action="store_true")
    ap.add_argument("--prereg", default="")
    ap.add_argument("--out", default="p12_verdict.json")
    a = ap.parse_args()
    if a.pathtest:
        formal("verdict_pathtest.json", pathtest=True)
    else:
        prereg_gate(a.prereg)
        formal(a.out)


if __name__ == "__main__":
    main()
