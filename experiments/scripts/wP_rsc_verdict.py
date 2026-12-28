import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "outputs/w2"
sys.path.insert(0, str(ROOT / "scripts"))
from wP_c1_verdict import c50_of
from wP_p2_verdict import metrics

POOLS = ("v2", "v3a", "v3b", "v3c", "v3d", "v3e")
KS = (0, 1, 2, 3, 4, 5)
LV = (0.4, 0.2, 0.1, 0.05, 0.025, 0.0125)
ARMS = ("S", "L", "F2", "LF2")
NB = 2000


def kappa(c):
    return math.log(1.0 / c) / math.log(20.0) if c and c > 0 and math.isfinite(c) else float("nan")


def read_m(lo, hi):
    return (
        "multiplicative"
        if lo >= 0.67 and hi <= 1.5
        else "below the product"
        if hi < 0.67
        else "above the product"
        if lo > 1.5
        else "inconclusive"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    S = json.load(open(W / "c1_build.json"))["scenes"]
    clean = json.load(open(W / "c1_clean_scenes.json"))
    res = {}
    for p in POOLS:
        for arm_file in (f"c1_{p}.json", f"g9c_{p}.json", f"rsc_{p}.json"):
            f = W / arm_file
            if not f.exists():
                if a.partial or arm_file.startswith("c1_"):
                    continue
                raise SystemExit(f"Missing {f}")
            for e in json.load(open(f))["per_scene"]:
                res.setdefault(e["scene"], {}).update(e["conds"])
    rows = []
    for sc in clean:
        v = S[sc]
        conds = res.get(sc, {})
        for arm in ARMS:
            for k in KS:
                c = f"c1{arm}_{k}"
                if c not in conds:
                    continue
                q = metrics(conds[c])
                rows.append(
                    {
                        "scene": sc,
                        "arm": arm,
                        "k": k,
                        "t": LV[k],
                        "ret": min(1.0, q["lead"] / v["m0"]),
                        "m": q["lead"],
                        "L": q["L"],
                        "wx": q["wx"],
                        "clr": q["clr"],
                    }
                )
    full_by = {
        arm: {
            s for s in clean if sum((1 for r in rows if r["arm"] == arm and r["scene"] == s)) == len(KS)
        }
        for arm in ARMS
    }
    print("Scenes with all six levels by condition", {k: len(v) for k, v in full_by.items()})
    full = sorted(set.intersection(*full_by.values()))
    if len(full) < len(clean) and (not a.partial):
        raise SystemExit(f"Only {len(full)} scenes contain all four conditions")
    R = [r for r in rows if r["scene"] in full]
    by = {s: [r for r in R if r["scene"] == s] for s in full}
    rep = {"n_scenes": len(full)}

    def c50s(rr):
        return {arm: c50_of([r for r in rr if r["arm"] == arm])[0] for arm in ARMS}

    est = c50s(R)
    rng = np.random.default_rng(3081)
    bt = []
    for _ in range(NB):
        bt.append(c50s([r for i in rng.integers(0, len(full), len(full)) for r in by[full[i]]]))
    ci = lambda x: [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]
    for arm in ARMS:
        ret = [float(np.mean([r["ret"] for r in R if r["arm"] == arm and r["k"] == k])) for k in KS]
        L = [float(np.mean([r["L"] for r in R if r["arm"] == arm and r["k"] == k])) for k in KS]
        wx = [float(np.mean([r["wx"] for r in R if r["arm"] == arm and r["k"] == k])) for k in KS]
        clr = [float(np.mean([r["clr"] for r in R if r["arm"] == arm and r["k"] == k])) for k in KS]
        rep[arm] = {
            "c50": est[arm],
            "ci": ci([b[arm] for b in bt]),
            "kappa": kappa(est[arm]),
            "retention": ret,
            "L": L,
            "wx": wx,
            "clr": clr,
        }
        print(
            f"  {arm:3s} | c50 {est[arm]:.4f} [{rep[arm]['ci'][0]:.4f}, {rep[arm]['ci'][1]:.4f}] (κ {kappa(est[arm]):.2f}) | retention "
            + " ".join((f"{x:.2f}" for x in ret))
            + " | distance in 3 s "
            + " ".join((f"{x:.1f}" for x in L))
            + " | weather mentions "
            + " ".join((f"{x:.2f}" for x in wx))
            + " | clear lane "
            + " ".join((f"{x:.2f}" for x in clr))
        )
    f = {
        "R_L": lambda e: e["L"] / e["S"],
        "R_F2": lambda e: e["F2"] / e["S"],
        "R_LF2": lambda e: e["LF2"] / e["S"],
        "m": lambda e: e["LF2"] * e["S"] / (e["L"] * e["F2"]),
        "kappa_LF2": lambda e: kappa(e["LF2"]),
    }
    for k, fn in f.items():
        rep[k] = [fn(est), ci([fn(b) for b in bt])]
    m, cm = rep["m"]
    kl = rep["kappa_LF2"][0]
    v1 = read_m(*cm)
    v2 = (
        "within the daytime real fog range in the second chamber dataset"
        if 0.49 <= kl <= 0.73
        else "above this range"
        if kl > 0.73
        else "below this range"
    )
    rep["RSc-1"] = v1
    rep["RSc-2"] = v2
    print(
        f"R_L {rep['R_L'][0]:.2f} {np.round(rep['R_L'][1], 2).tolist()}, R_F2 {rep['R_F2'][0]:.2f} {np.round(rep['R_F2'][1], 2).tolist()}, R_LF2 {rep['R_LF2'][0]:.2f} {np.round(rep['R_LF2'][1], 2).tolist()}, product {rep['R_L'][0] * rep['R_F2'][0]:.2f}"
    )
    print(
        f"Interaction ratio m = {m:.2f} [{cm[0]:.2f}, {cm[1]:.2f}] ({v1}) | κ(LF2) = {kl:.2f} {np.round(sorted(rep['kappa_LF2'][1]), 2).tolist()} ({v2})"
    )

    def v_safe(kap, V):
        por = kap * 0.766 * V
        return (-0.5 + math.sqrt(0.25 + 4 * por / 6)) / (2 / 6)

    rep["v_safe"] = {str(V): {arm: v_safe(kappa(est[arm]), V) for arm in ARMS} for V in (40, 20, 14, 10)}
    print(
        "  v_safe(m/s):"
        + ";".join(
            (
                f"V {V} m:" + " ".join((f"{arm} {rep['v_safe'][str(V)][arm]:.1f}" for arm in ARMS))
                for V in (40, 20, 14, 10)
            )
        )
    )
    Bd = json.load(open(W / "rsc_build.json"))["scenes"] if (W / "rsc_build.json").exists() else {}
    mm = [x for sc in full for x in Bd.get(sc, {}).values()]
    if mm:
        rep["s_band"] = float(np.median([x["s_LF2"] for x in mm]))
        print(f"  Median LF2 band fluctuation in lead vehicle boxes after encoding the front view at t0: {rep['s_band']:.2f}")
    (W / "rsc_verdict.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float))
    print("→", W / "rsc_verdict.json")


if __name__ == "__main__":
    main()
