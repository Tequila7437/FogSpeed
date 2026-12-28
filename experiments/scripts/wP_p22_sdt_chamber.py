import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main():
    plan = [
        i
        for i in json.load(open(ROOT / "outputs/p21_prep/plans/gate_all.json"))["items"]
        if i["chamber"] == "GRU"
    ]
    S = {}
    for m, t in (("10B", "10b"), ("FT", "ft")):
        S[m] = {}
        for l in open(ROOT / f"outputs/p21_prep/out/gate_{t}.jsonl"):
            r = json.loads(l)
            S[m][r["tag"]] = r["q"]["Q0"]["score"]
    out = {}
    rng = np.random.default_rng(20261207)
    for dn in ("day", "night"):
        strata = []
        for lv in range(20, 105, 5):
            pos = [
                i["tag"]
                for i in plan
                if i["dn"] == dn and i["level"] == lv and (i["scene"] in (2, 3, 4))
            ]
            neg = [i["tag"] for i in plan if i["dn"] == dn and i["level"] == lv and (i["scene"] == 1)]
            if pos and neg:
                strata.append((lv, pos, neg))

        def strat_auc(m, idx=None):
            num = den = 0.0
            for si, (lv, pos, neg) in enumerate(strata):
                pi, ni = (np.arange(len(pos)), np.arange(len(neg))) if idx is None else idx[si]
                sp = np.array([S[m][pos[k]] for k in pi])
                sn = np.array([S[m][neg[k]] for k in ni])
                num += ((sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :])).sum()
                den += len(sp) * len(sn)
            return num / den

        a10, aft = (strat_auc("10B"), strat_auc("FT"))
        d = []
        for _ in range(2000):
            idx = [
                (rng.integers(0, len(p), len(p)), rng.integers(0, len(n), len(n))) for _, p, n in strata
            ]
            d.append(strat_auc("FT", idx) - strat_auc("10B", idx))
        allp = [t for _, p, _ in strata for t in p]
        alln = [t for _, _, n in strata for t in n]
        h = {m: float(np.mean([S[m][t] > 0 for t in allp])) for m in S}
        fa = {m: float(np.mean([S[m][t] > 0 for t in alln])) for m in S}
        sn10 = np.array([S["10B"][t] for t in alln])
        thr = float(np.quantile(sn10, 1 - fa["FT"])) if 0 < fa["FT"] < 1 else 0.0
        h10 = float(np.mean([S["10B"][t] > thr for t in allp]))
        out[dn] = {
            "n_strata": len(strata),
            "n_pos": len(allp),
            "n_neg": len(alln),
            "auroc_10B": a10,
            "auroc_FT": aft,
            "dAUROC": aft - a10,
            "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "hit@0": h,
            "fa@0": fa,
            "10B_at_FT_fa": {"thr": thr, "hit": h10, "fa": float(np.mean(sn10 > thr))},
        }
        print(
            f"{dn:5s} | {len(strata)} strata, {len(allp)} positive and {len(alln)} negative examples | stratified AUROC 10B {a10:.3f} FT {aft:.3f} difference {aft - a10:+.3f} [{out[dn]['ci'][0]:+.3f}, {out[dn]['ci'][1]:+.3f}] | threshold 0 hit rate 10B {h['10B']:.2f} FT {h['FT']:.2f}, false alarm rate 10B {fa['10B']:.2f} FT {fa['FT']:.2f} | 10B hit rate at FT false alarm rate {h10:.2f} (threshold {thr:+.2f})"
        )
    (ROOT / "outputs/w2/p22a_sdt_chamber.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
