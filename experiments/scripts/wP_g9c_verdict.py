import argparse
import json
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
ARMS = ("S", "F1", "F2")
NB = 2000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    S = json.load(open(W / "c1_build.json"))["scenes"]
    clean = json.load(open(W / "c1_clean_scenes.json"))
    res = {}
    for p in POOLS:
        for arm_file in (f"c1_{p}.json", f"g9c_{p}.json"):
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
    have = {
        arm: len(
            {
                r["scene"]
                for r in rows
                if r["arm"] == arm
                and sum((1 for x in rows if x["arm"] == arm and x["scene"] == r["scene"])) == len(KS)
            }
        )
        for arm in ARMS
    }
    print("Scenes with all six levels by condition", have)
    full = sorted(
        set.intersection(
            *[
                {
                    r["scene"]
                    for r in rows
                    if r["arm"] == arm
                    and sum((1 for x in rows if x["arm"] == arm and x["scene"] == r["scene"])) == len(KS)
                }
                for arm in ARMS
            ]
        )
    )
    if len(full) < len(clean) and (not a.partial):
        raise SystemExit(f"Only {len(full)} scenes contain all three conditions")
    R = [r for r in rows if r["scene"] in full]
    by = {s: [r for r in R if r["scene"] == s] for s in full}
    rep = {"n_scenes": len(full)}

    def c50s(rr):
        return {arm: c50_of([r for r in rr if r["arm"] == arm])[0] for arm in ARMS}

    est = c50s(R)
    rng = np.random.default_rng(2931)
    bt = []
    for _ in range(NB):
        bt.append(c50s([r for i in rng.integers(0, len(full), len(full)) for r in by[full[i]]]))
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    for arm in ARMS:
        ret = [float(np.mean([r["ret"] for r in R if r["arm"] == arm and r["k"] == k])) for k in KS]
        L = [float(np.mean([r["L"] for r in R if r["arm"] == arm and r["k"] == k])) for k in KS]
        wx = [float(np.mean([r["wx"] for r in R if r["arm"] == arm and r["k"] == k])) for k in KS]
        clr = [float(np.mean([r["clr"] for r in R if r["arm"] == arm and r["k"] == k])) for k in KS]
        rep[arm] = {
            "c50": est[arm],
            "ci": ci([b[arm] for b in bt]),
            "retention": ret,
            "L": L,
            "wx": wx,
            "clr": clr,
        }
        print(
            f"  {arm:2s} | c50 {est[arm]:.4f} [{rep[arm]['ci'][0]:.4f}, {rep[arm]['ci'][1]:.4f}] | retention "
            + " ".join((f"{x:.2f}" for x in ret))
            + " | distance in 3 s "
            + " ".join((f"{x:.1f}" for x in L))
            + " | weather mentions "
            + " ".join((f"{x:.2f}" for x in wx))
            + " | clear lane "
            + " ".join((f"{x:.2f}" for x in clr))
        )
    for nm, arm, thr in (("G9c-1", "F2", 1.5), ("G9c-2", "F1", 1.0)):
        r = est[arm] / est["S"]
        c = ci([b[arm] / b["S"] for b in bt])
        v = bool(c[0] > thr)
        rep[nm] = {"ratio": r, "ci": c, "pass": v}
        print(
            f"({nm}) c50({arm})/c50(S) = {r:.2f} [{c[0]:.2f}, {c[1]:.2f}] → {('pass' if v else 'fail')}"
        )
    B = json.load(open(W / "g9c_build.json"))["scenes"]
    m = [x for sc in full for x in B.get(sc, {}).values()]
    if m:
        rep["s_band"] = {
            "F1": float(np.median([x["s_F1"] for x in m])),
            "F2": float(np.median([x["s_F2"] for x in m])),
        }
        print(
            f"  Median band fluctuations after encoding in lead vehicle boxes at t0 (front camera) | F1 {rep['s_band']['F1']:.2f}, F2 {rep['s_band']['F2']:.2f}"
        )
    (W / "g9c_verdict.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float))
    print("→", W / "g9c_verdict.json")


if __name__ == "__main__":
    main()
