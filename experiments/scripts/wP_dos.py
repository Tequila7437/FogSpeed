import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import wP_fx as F
import wP_nrw as N

W = ROOT / "outputs/w2"
C = ROOT / "cluster_hugsim"
SC2 = ("177619591943_0_200", "398895700423_0_200")
DOSE = {
    0: [],
    2: [25.0, 65.0],
    4: [5.0, 25.0, 45.0, 65.0],
    9: [5.0 + 10 * i for i in range(9)],
    18: [5.0 * i for i in range(1, 19)],
}


def walls(yp, xs):
    return [(round(-(yp(X) + sg * N.WALL), 3), X) for sg in (1.0, -1.0) for X in xs]


def cmd_scen():
    for n in DOSE:
        (C / f"clds_scen{n}").mkdir(exist_ok=False)
    for sc in SC2:
        base = json.load(open(W / f"hugsim/clnc/{sc}_nl_clear_lo00/run.json"))["scenario"]
        assert base["plan_list"] == [] and base["start_velo"] == 9.88989
        yp, _, _ = N.path_fn(sc)
        for n, xs in DOSE.items():
            b = dict(base)
            b["plan_list"] = [
                [lat, X, -0.3, 0.0, 0.0, N.CAR, "ConstantPlanner", {}] for lat, X in walls(yp, xs)
            ]
            fp = C / f"clds_scen{n}" / f"{sc}-nolead_v9.88989.yaml"
            assert not fp.exists()
            fp.write_text(json.dumps(b, indent=1))
        ref = json.load(open(C / "clcw_scen0" / f"{sc}-nolead_v9.88989.yaml"))
        new = json.load(open(C / "clds_scen18" / f"{sc}-nolead_v9.88989.yaml"))
        print(
            f"{sc} | saved five vehicle counts | vehicle placement at 18 cars compared with the reference wall: {('exact match' if sorted(map(tuple, [c[:2] for c in ref['plan_list']])) == sorted(map(tuple, [c[:2] for c in new['plan_list']])) else 'mismatch')}"
        )


def load():
    R = {}
    for n in DOSE:
        for r in F.runs_any(f"clds{n}", "lo", fogs=("S80",)):
            if r["scene"] in SC2:
                R[r["scene"], n, r["r"]] = {
                    "s48": F.s48(r["v"]),
                    "outcome": r["outcome"],
                    "run": r["run"],
                }
    return R


def boot(d, seed=20261315):
    d = np.asarray(d)
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return (float(d.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def cmd_check():
    R = {
        (sc, n, r): {"s48": 5.0 + 0.2 * np.log1p(n) + 0.01 * r}
        for sc in SC2
        for n in DOSE
        for r in range(16)
    }
    e = {
        n: np.mean([R[sc, n, r]["s48"] - R[sc, 0, r]["s48"] for sc in SC2 for r in range(16)])
        for n in DOSE
    }
    assert abs(e[18] - 0.2 * np.log(19)) < 1e-12 and e[4] - 0.5 * e[18] > 0
    yp = lambda X: 0.0
    w = walls(yp, DOSE[4])
    assert len(w) == 8 and all((abs(abs(c[0]) - 3.5) < 1e-09 for c in w))
    assert set(DOSE[2]) <= set(DOSE[4]) <= set(DOSE[9]) | {65.0} and set(DOSE[9]) <= set(DOSE[18])
    print("Self-test passed. Recovered the log response, checked saturation, and verified the nested vehicle placements")


def cmd_verdict():
    import wP_sxm as SX

    R = load()
    rep = {"n": {n: sum((1 for k in R if k[1] == n)) for n in DOSE}}
    print("Runs by number of vehicles", rep["n"])
    same = tot = 0
    for sc in SC2:
        for r in range(8):
            for n, sub in ((0, "clnc"), (18, "clcw0")):
                p0 = W / "hugsim" / sub / f"{sc}_nl_S80_lo{r:02d}" / "run.json"
                p1 = W / "hugsim" / f"clds{n}" / f"{sc}_nl_S80_lo{r:02d}" / "run.json"
                if p0.exists() and p1.exists():
                    tot += 1
                    same += int(
                        [e["v"] for e in json.load(open(p0))["log"]]
                        == [e["v"] for e in json.load(open(p1))["log"]]
                    )
    rep["DOS-0"] = bool(tot == 32 and same == 32)
    print(f"Exact matches with archived runs {same}/{tot} | {('pass' if rep['DOS-0'] else 'fail')}")
    keys = [(sc, r) for sc in SC2 for r in range(16) if all(((sc, n, r) in R for n in DOSE))]
    if len(keys) < 32:
        print(f"Only {len(keys)} complete pairs. Skipping the statistical test")
        (W / "dos_verdict.json").write_text(json.dumps(rep, indent=1))
        return
    E = {n: [R[sc, n, r]["s48"] - R[sc, 0, r]["s48"] for sc, r in keys] for n in DOSE}
    for n in (2, 4, 9, 18):
        rep[f"E{n}"] = boot(E[n])
    m18, ci18 = rep["E18"]
    rep["DOS-1"] = bool(m18 >= 1.0 and ci18[0] > 0)
    d = np.array(E[4]) - 0.5 * np.array(E[18])
    md, cid = boot(d)
    rep["sat"] = [md, cid]
    rep["DOS-2"] = bool(cid[0] > 0)
    rep["spearman"] = float(
        np.mean(
            [SX.sp(np.array(list(DOSE)), np.array([R[sc, n, r]["s48"] for n in DOSE])) for sc, r in keys]
        )
    )
    rep["scenes"] = {
        sc: {n: float(np.mean([R[sc, n, r]["s48"] for r in range(16)])) for n in DOSE} for sc in SC2
    }
    rep["outcomes"] = {n: dict(Counter((R[k]["outcome"] for k in R if k[1] == n))) for n in DOSE}
    print(
        "E(n):"
        + ", ".join(
            (
                f"{n} vehicles {rep[f'E{n}'][0]:+.2f} [{rep[f'E{n}'][1][0]:+.2f}, {rep[f'E{n}'][1][1]:+.2f}]"
                for n in (2, 4, 9, 18)
            )
        )
    )
    print(
        f"(DOS-1) E(18) {m18:+.2f} → {('pass' if rep['DOS-1'] else 'fail')};(DOS-2) E(4) − ½E(18) {md:+.2f} [{cid[0]:+.2f}, {cid[1]:+.2f}] → {('pass' if rep['DOS-2'] else 'fail')}"
    )
    print(
        f"   Mean paired Spearman correlation between vehicle count and s48 {rep['spearman']:+.2f} | by scene {rep['scenes']} | outcomes {rep['outcomes']}"
    )
    (W / "dos_verdict.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    {"scen": cmd_scen, "check": cmd_check, "verdict": cmd_verdict}[sys.argv[1]]()
