import json
import math
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "outputs/w2"
sys.path.insert(0, str(ROOT / "scripts"))
from wP_q2_text import cls

LEVELS = list(range(20, 101, 5))
FAMS = ("S", "L", "Lg")
NB = 2000
DCAR = {2: 16.0, 3: 13.0, 4: 21.5}


def v50(V, y):
    y = np.asarray(y, float)
    if y.min() >= 0.5:
        return "<20"
    if y.max() < 0.5:
        return ">100"
    x = np.log(np.asarray(V, float))
    s = least_squares(
        lambda p: 1 / (1 + np.exp(-p[1] * (x - p[0]))) - y,
        [math.log(30.0), 5.0],
        bounds=([math.log(5.0), 0.2], [math.log(400.0), 80.0]),
    )
    return round(float(np.exp(s.x[0])), 1)


def main():
    R = [json.loads(l) for l in open(W / "g8_vqa.jsonl")]
    Y = {}
    Q2 = {}
    for r in R:
        if r["cond"] == "real_q2":
            Q2.setdefault((r["scene"], r["dn"], r["level"]), []).append(cls(r["q"]["Q2"]["text"]))
        else:
            Y[r["cond"], r["scene"], r["dn"], r["level"], r["k"]] = (
                1.0 if r["q"]["Q1"]["score"] > 0 else 0.0
            )
    print(f"{len(R)} records, {len(Y)} Q1 responses and {sum((len(v) for v in Q2.values()))} full Q2 responses", flush=True)
    rep = {"n": len(R)}

    def rate(fam, sc, dn, lv, ks=range(10)):
        return float(np.mean([Y[fam, sc, dn, lv, k] for k in ks]))

    clear = {(sc, dn): rate("real", sc, dn, 0) for sc in (1, 2, 3, 4) for dn in ("day", "night")}
    rep["clear"] = {f"{sc}|{dn}": v for (sc, dn), v in clear.items()}
    print(
        "Positive response rate in clear weather (scene 1 has no car)"
        + ";".join((f"Scene {sc} {dn} {v:.2f}" for (sc, dn), v in sorted(clear.items())))
    )
    rep["gate"] = {}
    for dn in ("day", "night"):
        ok_dn = clear[1, dn] <= 0.2
        cells = [(sc, dn) for sc in (2, 3, 4) if ok_dn and clear[sc, dn] >= 0.8]
        rep["gate"][dn] = {"scene1_ok": bool(ok_dn), "cells": [c[0] for c in cells]}
        print(
            f"Eligibility {dn} | scene 1 clear {clear[1, dn]:.2f} ({('pass' if ok_dn else 'failed the eligibility check for this time of day')}) | vehicle scenes included {[c[0] for c in cells]}"
        )
    f2 = lambda x: f"{x:.2f}"
    for dn in ("day", "night"):
        for sc in (1, 2, 3, 4):
            print(f"  Scene {sc} {dn} (visibility 20 to 100 m)")
            for fam in ("real",) + FAMS:
                print(
                    f"     {fam:4s} "
                    + " ".join((f2(rate(fam, sc, dn, V)) for V in LEVELS))
                    + f" | midpoint {v50(LEVELS, [rate(fam, sc, dn, V) for V in LEVELS])}"
                )
    rep["rates"] = {
        f"{fam}|{sc}|{dn}": [rate(fam, sc, dn, V) for V in LEVELS]
        for fam in ("real",) + FAMS
        for sc in (1, 2, 3, 4)
        for dn in ("day", "night")
    }
    rep["v50"] = {k: v50(LEVELS, v) for k, v in rep["rates"].items()}

    def stats(cells, ks_of):
        dS = []
        E = {f: [] for f in FAMS}
        for sc, dn in cells:
            for V in LEVELS:
                ks = ks_of((sc, dn), V)
                rr = rate("real", sc, dn, V, ks)
                rs = {f: rate(f, sc, dn, V, ks) for f in FAMS}
                dS.append(rs["S"] - rr)
                for f in FAMS:
                    E[f].append(abs(rs[f] - rr))
        return (float(np.mean(dS)), {f: float(np.mean(E[f])) for f in FAMS})

    for dn in ("day", "night"):
        cells = [(sc, dn) for sc in rep["gate"][dn]["cells"]]
        if not cells:
            rep[dn] = None
            print(f"{dn} has no eligible conditions for the comparison")
            continue
        d0, e0 = stats(cells, lambda c, V: range(10))
        rng = np.random.default_rng(2801 if dn == "day" else 2802)
        bt = []
        for _ in range(NB):
            pick = {}
            bt.append(
                stats(cells, lambda c, V: pick.setdefault((c, V), rng.integers(0, 10, 10).tolist()))
            )
        ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
        cD = ci([b[0] for b in bt])
        cE = {f: ci([b[1][f] for b in bt]) for f in FAMS}
        cSL = ci([b[1]["S"] - b[1]["Lg"] for b in bt])
        cSL2 = ci([b[1]["S"] - b[1]["L"] for b in bt])
        v1 = bool(cD[0] > 0.05)
        v2 = bool(e0["L"] < e0["S"] and e0["Lg"] < e0["S"] and (cSL[0] > 0 or cSL[1] < 0))
        v3 = bool(e0["Lg"] <= 0.05)
        rep[dn] = {
            "cells": [c[0] for c in cells],
            "D_S": d0,
            "D_S_ci": cD,
            "E": e0,
            "E_ci": cE,
            "E_S_minus_Lg": e0["S"] - e0["Lg"],
            "E_S_minus_Lg_ci": cSL,
            "E_S_minus_L": e0["S"] - e0["L"],
            "E_S_minus_L_ci": cSL2,
            "G8-1": v1,
            "G8-2": v2,
            "G8-3": v3,
        }
        tag = "primary comparison" if dn == "day" else "nighttime diagnostics"
        print(
            f"{dn} ({tag}) | conditions {[c[0] for c in cells]} | mean R_S − R_real {d0:+.3f} [{cD[0]:+.3f}, {cD[1]:+.3f}] | mean absolute error S {e0['S']:.3f} L {e0['L']:.3f} Lg {e0['Lg']:.3f} | S − Lg {e0['S'] - e0['Lg']:+.3f} [{cSL[0]:+.3f}, {cSL[1]:+.3f}] | S − L {e0['S'] - e0['L']:+.3f} [{cSL2[0]:+.3f}, {cSL2[1]:+.3f}]"
        )
        print(
            f"   (G8-1) {('pass' if v1 else 'fail')};(G8-2) {('pass' if v2 else 'fail')};(G8-3) {('pass' if v3 else 'fail')}"
        )
    print(
        "Positive response rate by transmittance at the vehicle for real fog, S, and L. Vehicle distances are 21.5 m in scene 4, about 13 m in scene 3, and 16 m for the nearer car in scene 2"
    )
    for dn in ("day", "night"):
        for sc in rep["gate"][dn]["cells"] if rep["gate"][dn]["cells"] else []:
            print(
                f"   Scene {sc} {dn}"
                + " ".join(
                    (
                        f"t{math.exp(-2.996 * DCAR[sc] / V):.2f}:{rate('real', sc, dn, V):.1f}/{rate('S', sc, dn, V):.1f}/{rate('L', sc, dn, V):.1f}"
                        for V in LEVELS[:8]
                    )
                )
            )
    q2 = {
        f"{sc}|{dn}|{lv}": {c: v.count(c) for c in ("yes", "no", "other")}
        for (sc, dn, lv), v in sorted(Q2.items())
    }
    rep["Q2"] = q2
    for dn in ("day", "night"):
        print(
            f"Fog detection in full Q2 responses ({dn}) "
            + ";".join(
                (
                    f"V {(lv if lv else 'clear')} | fraction reporting fog {np.mean([q2[f'{sc}|{dn}|{lv}']['yes'] / 10 for sc in (1, 2, 3, 4)]):.2f}"
                    for lv in (0, 20, 40, 80)
                )
            )
        )
    (W / "g8_verdict.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print("→", W / "g8_verdict.json")


if __name__ == "__main__":
    main()
