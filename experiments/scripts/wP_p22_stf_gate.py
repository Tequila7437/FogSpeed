import json
import math
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
D50_GRID = np.exp(np.linspace(math.log(5.0), math.log(300.0), 300))
K_GRID = np.exp(np.linspace(math.log(0.01), math.log(1.0), 60))
NB = 2000
SPLITS = (
    "dense_fog_day",
    "dense_fog_night",
    "light_fog_day",
    "light_fog_night",
    "val_clear_day",
    "val_clear_night",
)
BINS = (0, 20, 40, 60, 90, 1000000000.0)


def load(p):
    out = {}
    for l in open(p):
        r = json.loads(l)
        out[r["tag"]] = {k: v["score"] for k, v in r.get("q", {}).items()}
    return out


def seen(s, defn):
    if s is None or "Q0" not in s:
        return None
    return s["Q0"] > 0 if defn == "q0" else s["Q0"] > 0 and s.get("Q2", 9) <= 0.5


def fit_d50(D, y, w=None):
    D = np.asarray(D, float)
    y = np.asarray(y, float)
    w = np.ones_like(D) if w is None else np.asarray(w, float)
    on = w > 0
    if on.sum() < 5:
        return None
    near = on & (D <= 25.0)
    top = float(np.sum(w[near] * y[near]) / np.sum(w[near])) if np.sum(w[near]) >= 10 else 0.95
    top = min(max(top, 0.05), 0.999)
    Dm, ym, wm = (D[on], y[on], w[on])
    edges = np.arange(0, Dm.max() + 10, 10.0)
    rates = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (Dm > a) & (Dm <= b)
        if wm[m].sum() >= 3:
            rates.append(float(np.sum(wm[m] * ym[m]) / wm[m].sum()))
    if rates and all((r >= top / 2 for r in rates)):
        return (float(Dm.max()), float("nan"), "L", top)
    if rates and all((r < top / 2 for r in rates)):
        return (float(Dm.min()), float("nan"), "R", top)
    p = top / (1.0 + np.exp(K_GRID[None, :, None] * (Dm[None, None, :] - D50_GRID[:, None, None])))
    p = np.clip(p, 1e-09, 1 - 1e-09)
    nll = -(wm * (ym * np.log(p) + (1 - ym) * np.log(1 - p))).sum(-1)
    i, j = np.unravel_index(int(np.argmin(nll)), nll.shape)
    return (float(D50_GRID[i]), float(K_GRID[j]), "", top)


def analyse(plan, S, defns=("gate", "q0")):
    items = plan["items"]
    recs = sorted({i["rec"] for i in items})
    ridx = {r: n for n, r in enumerate(recs)}
    rng = np.random.default_rng(20261207)
    W = [
        np.bincount(rng.integers(0, len(recs), len(recs)), minlength=len(recs)).astype(float)
        for _ in range(NB)
    ]
    out = {}
    for d in defns:
        for sp in SPLITS:
            g = [i for i in items if i["cond"] == sp]
            veh = [i for i in g if i["D"] is not None]
            emp = [i for i in g if i["empty"]]
            res = {
                "n_vehicle_frames": len(veh),
                "n_empty_frames": len(emp),
                "n_recordings": len({i["rec"] for i in g}),
            }
            for m, s in S.items():
                ys = [seen(s.get(i["tag"]), d) for i in veh]
                if None in ys or not veh:
                    res[m] = {"missing": True}
                    continue
                D = [i["D"] for i in veh]
                f = fit_d50(D, ys)
                fp = [seen(s.get(i["tag"]), d) for i in emp]
                bins = {}
                for a, b in zip(BINS[:-1], BINS[1:]):
                    sel = [y for x, y in zip(D, ys) if a < x <= b]
                    bins[f"{a}-{(b if b < 100000000.0 else 'inf')}"] = (
                        round(float(np.mean(sel)), 3) if sel else None,
                        len(sel),
                    )
                vet = [s[i["tag"]]["Q0"] > 0 and s[i["tag"]].get("Q2", -9) > 0.5 for i in veh]
                res[m] = {
                    "D50": f[0] if f else None,
                    "k": f[1] if f else None,
                    "cens": f[2] if f else None,
                    "top": f[3] if f else None,
                    "bins": bins,
                    "fp_rate": float(np.mean(fp)) if fp and None not in fp else None,
                    "vetoed_vehicle_frames": float(np.mean(vet)),
                }
                rw = np.array([ridx[i["rec"]] for i in veh])
                res[m]["_boot"] = np.array(
                    [(lambda r: r[0] if r else np.nan)(fit_d50(D, ys, w[rw])) for w in W]
                )
            if (
                all((m in res and (not res[m].get("missing")) for m in ("10B", "FT")))
                and res["10B"]["D50"]
                and res["FT"]["D50"]
            ):
                b10, bft = (res["10B"]["_boot"], res["FT"]["_boot"])
                ok = np.isfinite(b10) & np.isfinite(bft) & (b10 > 0)
                lr = np.log(bft[ok] / b10[ok])
                res["FT/10B"] = {
                    "ratio": res["FT"]["D50"] / res["10B"]["D50"],
                    "ci": [float(np.exp(np.percentile(lr, 2.5))), float(np.exp(np.percentile(lr, 97.5)))]
                    if len(lr) > 100
                    else None,
                    "cens": (res["10B"]["cens"] or "") + "|" + (res["FT"]["cens"] or ""),
                    "n_boot_ok": int(ok.sum()),
                }
                pdiff = {}
                for a, b in zip(BINS[:-1], BINS[1:]):
                    fr = [i for i in veh if a < i["D"] <= b]
                    if fr:
                        pdiff[f"{a}-{(b if b < 100000000.0 else 'inf')}"] = {
                            "FT_only": sum(
                                (
                                    seen(S["FT"][i["tag"]], d) and (not seen(S["10B"][i["tag"]], d))
                                    for i in fr
                                )
                            ),
                            "10B_only": sum(
                                (
                                    seen(S["10B"][i["tag"]], d) and (not seen(S["FT"][i["tag"]], d))
                                    for i in fr
                                )
                            ),
                            "n": len(fr),
                        }
                res["paired_bins"] = pdiff
            out[f"{d}|{sp}"] = res
    return out


def strip(o):
    return {
        k: {
            m: {q: x for q, x in v.items() if q != "_boot"} if isinstance(v, dict) else v
            for m, v in r.items()
        }
        for k, r in o.items()
    }


def selftest():
    rng = np.random.default_rng(0)
    D = rng.uniform(5, 120, 400)
    p = 0.95 / (1 + np.exp(0.1 * (D - 60)))
    y = rng.random(400) < p
    f = fit_d50(D, y)
    assert f and abs(f[0] - 60) < 8 and (f[2] == ""), f
    f2 = fit_d50(D, np.ones(400, bool))
    assert f2[2] == "L", f2
    print("selftest ok")


def main():
    if "--selftest" in sys.argv:
        return selftest()
    plan = json.load(open(ROOT / "outputs/p22_prep/plans/stf_gate.json"))
    S = {
        m: load(ROOT / f"outputs/p22_prep/out/stf_{t}.jsonl")
        for m, t in (("10B", "10b"), ("FT", "ft"))
        if (ROOT / f"outputs/p22_prep/out/stf_{t}.jsonl").exists()
    }
    out = analyse(plan, S)
    for k, r in out.items():
        line = f"{k}:" + ";".join(
            (
                f"{m} D50 {r[m]['D50']:.1f}{r[m]['cens']} false alarms {r[m]['fp_rate']:.3f} veto {r[m]['vetoed_vehicle_frames']:.3f}"
                for m in ("10B", "FT")
                if m in r and (not r[m].get("missing")) and r[m]["D50"]
            )
        )
        if "FT/10B" in r:
            line += f";FT/10B {r['FT/10B']['ratio']:.3f} {r['FT/10B']['ci']}"
        print(line)
    (ROOT / "outputs/w2/p22a_stf.json").write_text(
        json.dumps(strip(out), ensure_ascii=False, indent=1, default=float)
    )


if __name__ == "__main__":
    main()
