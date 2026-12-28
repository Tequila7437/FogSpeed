import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def auroc(pos, neg, wp=None, wn=None):
    pos, neg = (np.asarray(pos, float), np.asarray(neg, float))
    wp = np.ones_like(pos) if wp is None else np.asarray(wp, float)
    wn = np.ones_like(neg) if wn is None else np.asarray(wn, float)
    if wp.sum() == 0 or wn.sum() == 0:
        return np.nan
    gt = (pos[:, None] > neg[None, :]).astype(float) + 0.5 * (pos[:, None] == neg[None, :])
    return float((wp[:, None] * wn[None, :] * gt).sum() / (wp.sum() * wn.sum()))


def main():
    plan = json.load(open(ROOT / "outputs/p22_prep/plans/stf_gate.json"))
    S = {}
    for m, t in (("10B", "10b"), ("FT", "ft")):
        S[m] = {
            json.loads(l)["tag"]: json.loads(l)["q"]["Q0"]["score"]
            for l in open(ROOT / f"outputs/p22_prep/out/stf_{t}.jsonl")
        }
    it = plan["items"]
    out = {}
    rng = np.random.default_rng(20261207)
    groups = {
        "dense_fog": ("dense_fog_day", "dense_fog_night"),
        "dense_fog_day": ("dense_fog_day",),
        "dense_fog_night": ("dense_fog_night",),
        "light_fog": ("light_fog_day", "light_fog_night"),
        "clear": ("val_clear_day", "val_clear_night"),
    }
    for gname, conds in groups.items():
        g = [i for i in it if i["cond"] in conds]
        recs = sorted({i["rec"] for i in g})
        W = [
            np.bincount(rng.integers(0, len(recs), len(recs)), minlength=len(recs)).astype(float)
            for _ in range(2000)
        ]
        neg = [i for i in g if i["empty"]]
        rn = np.array([recs.index(i["rec"]) for i in neg])
        for band, (lo, hi) in (
            ("all", (0, 1000000000.0)),
            ("<=40", (0, 40)),
            ("40-75", (40, 75)),
            (">75", (75, 1000000000.0)),
        ):
            pos = [i for i in g if i["D"] is not None and lo < i["D"] <= hi]
            if len(pos) < 10 or len(neg) < 10:
                continue
            rp = np.array([recs.index(i["rec"]) for i in pos])
            res = {"n_pos": len(pos), "n_neg": len(neg)}
            for m in ("10B", "FT"):
                sp = np.array([S[m][i["tag"]] for i in pos])
                sn = np.array([S[m][i["tag"]] for i in neg])
                res[m] = {
                    "auroc": auroc(sp, sn),
                    "hit@0": float((sp > 0).mean()),
                    "fa@0": float((sn > 0).mean()),
                }
            sp10 = np.array([S["10B"][i["tag"]] for i in pos])
            sn10 = np.array([S["10B"][i["tag"]] for i in neg])
            fa_ft = res["FT"]["fa@0"]
            thr = float(np.quantile(sn10, 1 - fa_ft)) if 0 < fa_ft < 1 else 0.0
            res["10B_at_FT_fa"] = {
                "thr": thr,
                "hit": float((sp10 > thr).mean()),
                "fa": float((sn10 > thr).mean()),
            }
            d = []
            for w in W:
                a1 = auroc(
                    [S["FT"][i["tag"]] for i in pos], [S["FT"][i["tag"]] for i in neg], w[rp], w[rn]
                )
                a0 = auroc(sp10, sn10, w[rp], w[rn])
                d.append(a1 - a0)
            d = np.array([q for q in d if np.isfinite(q)])
            res["dAUROC"] = {
                "point": res["FT"]["auroc"] - res["10B"]["auroc"],
                "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            }
            out[f"{gname}|{band}"] = res
            print(
                f"{gname:16s} {band:6s} | {len(pos):3d} positive and {len(neg):3d} negative examples | AUROC 10B {res['10B']['auroc']:.3f} FT {res['FT']['auroc']:.3f} difference {res['dAUROC']['point']:+.3f} [{res['dAUROC']['ci'][0]:+.3f}, {res['dAUROC']['ci'][1]:+.3f}] | threshold 0 hit rate 10B {res['10B']['hit@0']:.2f} FT {res['FT']['hit@0']:.2f}, false alarm rate 10B {res['10B']['fa@0']:.2f} FT {res['FT']['fa@0']:.2f} | 10B at FT false alarm rate {res['10B_at_FT_fa']['fa']:.2f} has hit rate {res['10B_at_FT_fa']['hit']:.2f} (threshold {thr:+.2f})"
            )
    (ROOT / "outputs/w2/p22a_sdt.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
