import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wP_fx as F

W = Path(__file__).resolve().parent.parent / "outputs/w2"
K2 = ("0000_770_970", "0000_3600_3800")
W2 = ("177619591943_0_200", "398895700423_0_200")
SC4 = K2 + W2
FOGS = ("clear", "S80")


def boot(d, seed=20261264):
    d = np.asarray(d)
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return (float(d.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def load():
    R = {}
    for sub, arm, scs in (
        ("clnc", "none", SC4),
        ("clnc2", "R", W2),
        ("clrsr", "R", K2),
        ("clrsl", "L", SC4),
    ):
        for r in F.runs_any(sub, "lo", fogs=FOGS):
            if r["scene"] not in scs:
                continue
            J = json.load(open(W / "hugsim" / sub / r["run"] / "run.json"))
            g = [e.get("gap") for e in J["log"] if e.get("gap") is not None]
            L = [
                json.loads(q)
                for q in open(W / "hugsim" / sub / r["run"] / "client_log.jsonl")
                if q.strip()
            ]
            P = [e for e in L if e.get("kind") == "plan"]
            R[r["scene"], r["fog"], arm, r["r"]] = {
                "s48": F.s48(r["v"]),
                "outcome": r["outcome"],
                "amp": max(g) - min(g) if g else None,
                "nudge": float(np.mean([e["coc"].lower().startswith("nudge") for e in P]))
                if P
                else None,
                "ncar": len(J["scenario"]["plan_list"]),
            }
    return R


def diff(R, a, b, scs):
    return [
        (sc, fog, r, R[sc, fog, a, r]["s48"] - R[sc, fog, b, r]["s48"])
        for sc in scs
        for fog in FOGS
        for r in range(8)
        if (sc, fog, a, r) in R and (sc, fog, b, r) in R
    ]


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        rng = np.random.default_rng(1)
        d = 0.6 + rng.normal(0, 0.8, 64)
        m, ci = boot(d)
        assert abs(m - d.mean()) < 1e-12 and ci[0] < m < ci[1]
        print("Self-test passed")
        return
    R = load()
    rep = {"n": dict(Counter((k[2] for k in R)))}
    print("Run counts", rep["n"])
    bad = [k for k, v in R.items() if v["ncar"] != (0 if k[2] == "none" else 4)]
    rep["n_bad_cars"] = len(bad)
    amp = [v["amp"] for k, v in R.items() if k[2] != "none"]
    rep["amp_min"] = float(min(amp)) if amp else None
    print(f"   {len(bad)} vehicle count mismatches | minimum change in distance to the nearest added vehicle {rep['amp_min']}")
    for name, a, b, scs in (
        ("R-none|kitti", "R", "none", K2),
        ("L-none|all", "L", "none", SC4),
        ("R-none|waymo", "R", "none", W2),
        ("L-none|kitti", "L", "none", K2),
        ("L-none|waymo", "L", "none", W2),
        ("R-L|waymo", "R", "L", W2),
        ("R-L|kitti", "R", "L", K2),
    ):
        P = diff(R, a, b, scs)
        if not P:
            continue
        m, ci = boot([q[3] for q in P])
        ps = {sc: float(np.mean([q[3] for q in P if q[0] == sc])) for sc in scs}
        pf = {fog: boot([q[3] for q in P if q[1] == fog]) for fog in FOGS}
        rep[name] = {"d": m, "ci": ci, "n": len(P), "per_scene": ps, "per_fog": pf}
        print(
            f"   {name} {m:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] (n={len(P)}) | by scene "
            + " ".join((f"{k[:4]} {v:+.2f}" for k, v in ps.items()))
            + " | by fog condition "
            + " ".join((f"{f} {v[0]:+.2f} [{v[1][0]:+.2f}, {v[1][1]:+.2f}]" for f, v in pf.items()))
        )
    for arm in ("none", "R", "L"):
        oc = Counter((v["outcome"] for k, v in R.items() if k[2] == arm))
        nd = [v["nudge"] for k, v in R.items() if k[2] == arm and v["nudge"] is not None]
        rep[f"outcome|{arm}"] = dict(oc)
        rep[f"nudge|{arm}"] = float(np.mean(nd)) if nd else None
        print(f"      {arm} | outcomes {dict(oc)}, nudge rate {rep[f'nudge|{arm}']}")
    q1, q2 = (rep.get("R-none|kitti"), rep.get("L-none|all"))
    rep["RSC-1"] = bool(q1 and q1["n"] == 32 and (q1["d"] >= 0.3) and (q1["ci"][0] > 0))
    rep["RSC-2"] = bool(q2 and q2["n"] == 64 and (q2["d"] >= 0.3) and (q2["ci"][0] > 0))
    print(
        f"(RSC-1) {('pass' if rep['RSC-1'] else 'fail')};(RSC-2) {('pass' if rep['RSC-2'] else 'fail')}"
    )
    (W / "rsc_verdict.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
