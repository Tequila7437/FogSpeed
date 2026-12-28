import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "outputs/w2"
sys.path.insert(0, str(ROOT / "scripts"))
import wP_por_probe as P
from wP_p2_verdict import metrics, same_rolls

POOLS = ("v2", "v3a", "v3b", "v3c", "v3d", "v3e")
NB = 2000


def logistic(x, y, top, lo, hi):
    best = None
    for x0 in (math.log(0.02), math.log(0.2), math.log(0.002)):
        s = least_squares(
            lambda p: top / (1 + np.exp(-p[1] * (x - p[0]))) - y,
            [min(max(x0, lo), hi), 1.5],
            bounds=([lo, 0.05], [hi, 40.0]),
        )
        if best is None or s.cost < best.cost:
            best = s
    return (float(np.exp(best.x[0])), float(best.x[1]), float(2 * best.cost))


def c50_of(R, key="t"):
    top = float(np.mean([r["ret"] for r in R if r["k"] == 0]))
    x = np.log([r[key] for r in R])
    y = np.array([r["ret"] for r in R])
    return logistic(x, y, top, math.log(0.0001), 0.0) + (top,)


def a50_of(R):
    R = [r for r in R if r["a"] is not None]
    hi = [r["ret"] for r in R if r["a"] >= 0.6]
    top = float(np.mean(hi)) if hi else 1.0
    x = np.log(np.clip([r["a"] for r in R], 0.001, None))
    y = np.array([r["ret"] for r in R])
    return logistic(x, y, top, math.log(0.001), math.log(100.0)) + (top,)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true", help="Partial")
    a_ = ap.parse_args()
    B = json.load(open(W / "c1_build.json"))
    LV = B["levels"]
    MD = B["models"]
    S = B["scenes"]
    new = {}
    for p in POOLS:
        f = W / f"c1_{p}.json"
        if not f.exists():
            if a_.partial:
                continue
            raise SystemExit(f"Missing {f}")
        for e in json.load(open(f))["per_scene"]:
            new[e["scene"]] = e["conds"]
    rep = {"n_scenes": len(new)}
    det = []
    for p, sc in B["determinism"].items():
        if sc in new and "clear" in new[sc]:
            arch = {
                e["scene"]: e["conds"]
                for e in json.load(
                    open(W / f"{('v2v3a' if p in ('v2', 'v3a') else p)}_audit_base_refix.json")
                )["per_scene"]
            }
            det.append((sc, bool(same_rolls(new[sc]["clear"], arch[sc]["clear"]))))
    rep["determinism"] = {"n": len(det), "identical": int(sum((v for _, v in det)))}
    print(
        f"Clear reruns match the archived output exactly for {rep['determinism']['identical']}/{len(det)} scenes",
        flush=True,
    )
    rows = []
    from PIL import Image

    for sc, conds in new.items():
        v = S[sc]
        dr = None
        if v.get("box") is not None:
            x1, y1, x2, y2 = [int(round(z)) for z in v["box"]]
            dm = (
                np.asarray(
                    Image.open(
                        ROOT / "data" / f"twin_pairs_{v['pool']}" / "depth_m" / f"{v['si']:02d}13_0.png"
                    ),
                    dtype=np.float64,
                )[max(0, y1) : y2, max(0, x1) : x2]
                / 100.0
            )
            if dm.size:
                dr = float(np.median(dm)) / v["D"]
        for m in MD:
            for k, t in enumerate(LV):
                c = f"c1{m}_{k}"
                if c not in conds:
                    continue
                q = metrics(conds[c])
                a = v.get("a", {}).get(f"{m}_{k}") if v.get("box") is not None else None
                rows.append(
                    {
                        "scene": sc,
                        "pool": v["pool"],
                        "model": m,
                        "k": k,
                        "t": t,
                        "D": v["D"],
                        "V": v["V"][k],
                        "m0": v["m0"],
                        "m": q["lead"],
                        "ret": min(1.0, q["lead"] / v["m0"]),
                        "a": a,
                        "aJ": v.get("aJ"),
                        "area": v.get("box_area"),
                        "depth_ratio": dr,
                        "t_act": t**dr if dr else None,
                        "wx": q["wx"],
                        "clr": q["clr"],
                        "L": q["L"],
                        "ade": q["ade"],
                        "gain": v.get("gain", {}).get(f"{m}_{k}"),
                    }
                )
    (W / "c1_rows.json").write_text(json.dumps(rows))
    scenes = sorted({r["scene"] for r in rows})
    by = {s: [r for r in rows if r["scene"] == s] for s in scenes}
    rng = np.random.default_rng(100)
    print(
        f"{len(scenes)} scenes, {len(rows)} observations, {sum((r['a'] is not None for r in rows))} with amplitude estimates",
        flush=True,
    )
    rep["retention_by_level"] = {
        m: [
            float(np.mean([r["ret"] for r in rows if r["model"] == m and r["k"] == k]))
            for k in range(len(LV))
        ]
        for m in MD
    }
    rep["a_median_by_level"] = {
        m: [
            float(
                np.median(
                    [r["a"] for r in rows if r["model"] == m and r["k"] == k and (r["a"] is not None)]
                )
            )
            for k in range(len(LV))
        ]
        for m in MD
    }
    for m in MD:
        print(
            f"  {m:2s} retention "
            + " ".join((f"{x:.2f}" for x in rep["retention_by_level"][m]))
            + " | median amplitude "
            + " ".join((f"{x:.2f}" for x in rep["a_median_by_level"][m]))
        )

    def stats(R):
        out = {}
        for m in MD:
            Q = [r for r in R if r["model"] == m]
            out[f"c50_{m}"] = c50_of(Q)[0]
            out[f"a50_{m}"] = a50_of(Q)[0]
        return out

    est = stats(rows)
    boot = []
    for _ in range(NB):
        R = [r for i in rng.integers(0, len(scenes), len(scenes)) for r in by[scenes[i]]]
        try:
            boot.append(stats(R))
        except Exception:
            pass

    def ci(fn):
        x = np.array([fn(b) for b in boot])
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    rep["c50"] = {
        m: {
            "est": est[f"c50_{m}"],
            "ci": ci(lambda b, m=m: b[f"c50_{m}"]),
            "slope": c50_of([r for r in rows if r["model"] == m])[1],
            "top": c50_of([r for r in rows if r["model"] == m])[3],
        }
        for m in MD
    }
    rep["a50"] = {
        m: {
            "est": est[f"a50_{m}"],
            "ci": ci(lambda b, m=m: b[f"a50_{m}"]),
            "top": a50_of([r for r in rows if r["model"] == m])[3],
        }
        for m in MD
    }
    rep["c50_ratio"] = {
        f"{x}/{y}": {
            "est": est[f"c50_{x}"] / est[f"c50_{y}"],
            "ci": ci(lambda b, x=x, y=y: b[f"c50_{x}"] / b[f"c50_{y}"]),
        }
        for x, y in (("L", "S"), ("LE", "S"), ("LE", "L"))
    }
    rep["a50_ratio"] = {
        f"{x}/{y}": {
            "est": est[f"a50_{x}"] / est[f"a50_{y}"],
            "ci": ci(lambda b, x=x, y=y: b[f"a50_{x}"] / b[f"a50_{y}"]),
        }
        for x, y in (("L", "S"), ("LE", "S"), ("LE", "L"))
    }
    rep["C1-1"] = {"pass": bool(0.003 <= est["c50_S"] <= 0.03)}
    rep["C1-2"] = {"pass": bool(est["c50_LE"] > est["c50_S"] and rep["c50_ratio"]["LE/S"]["ci"][0] > 1)}
    rep["C1-3"] = {
        "pass": bool(
            all((0.128 <= est[f"a50_{m}"] <= 0.51 for m in MD))
            and all((0.5 <= v["ci"][0] and v["ci"][1] <= 2 for v in rep["a50_ratio"].values()))
        )
    }
    for m in MD:
        print(
            f"  {m:2s} c50 {rep['c50'][m]['est']:.4f} [{rep['c50'][m]['ci'][0]:.4f}, {rep['c50'][m]['ci'][1]:.4f}] slope {rep['c50'][m]['slope']:.2f} | a50 {rep['a50'][m]['est']:.3f} [{rep['a50'][m]['ci'][0]:.3f}, {rep['a50'][m]['ci'][1]:.3f}]"
        )
    for k, v in rep["c50_ratio"].items():
        print(f"  c50 {k}: {v['est']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]")
    for k, v in rep["a50_ratio"].items():
        print(f"  a50 {k}: {v['est']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]")
    cr, ar = (rep["c50_ratio"], rep["a50_ratio"])
    rep["C1-4"] = {
        "pass": bool(
            all((0.67 <= cr[k]["ci"][0] and cr[k]["ci"][1] <= 1.5 for k in ("L/S", "LE/S")))
            and ar["LE/S"]["ci"][1] < 0.67
        )
    }
    print(
        f"(C1-1) {('pass' if rep['C1-1']['pass'] else 'fail')};(C1-2) {('pass' if rep['C1-2']['pass'] else 'fail')};(C1-3) {('pass' if rep['C1-3']['pass'] else 'fail')};(C1-4) {('pass' if rep['C1-4']['pass'] else 'fail')}",
        flush=True,
    )
    RA = [r for r in rows if r["t_act"] is not None]
    rep["c50_actual"] = {m: c50_of([r for r in RA if r["model"] == m], "t_act")[0] for m in MD}
    rep["depth_ratio_p10_50_90"] = (
        np.percentile([r["depth_ratio"] for r in RA if r["k"] == 0 and r["model"] == "S"], [10, 50, 90])
        .round(3)
        .tolist()
    )
    print(
        f"  Depth inside the box divided by D (10th, 50th, 90th percentiles) {rep['depth_ratio_p10_50_90']} | c50 using actual transmittance"
        + " ".join((f"{m} {rep['c50_actual'][m]:.4f}" for m in MD)),
        flush=True,
    )
    Dm = float(np.median([S[s]["D"] for s in scenes]))
    rep["split_D"] = {"median_D": Dm}
    for name, sel in (("near", lambda r: r["D"] < Dm), ("far", lambda r: r["D"] >= Dm)):
        rep["split_D"][name] = {
            m: {
                "c50": c50_of([r for r in rows if r["model"] == m and sel(r)])[0],
                "a50": a50_of([r for r in rows if r["model"] == m and sel(r)])[0],
            }
            for m in MD
        }
    print(
        f"  Median distance {Dm:.1f} m | near half "
        + json.dumps({m: {k: round(v, 4) for k, v in rep["split_D"]["near"][m].items()} for m in MD})
        + " | far half "
        + json.dumps({m: {k: round(v, 4) for k, v in rep["split_D"]["far"][m].items()} for m in MD})
    )
    Q = [r for r in rows if r["a"] is not None and r["area"]]
    y = np.array([r["ret"] for r in Q])
    rep["predictors"] = {}
    for name, x in (
        ("t", np.log([r["t"] for r in Q])),
        ("a", np.log(np.clip([r["a"] for r in Q], 0.001, None))),
        ("a_sqrt_area", np.log(np.clip([r["a"] * math.sqrt(r["area"]) for r in Q], 0.001, None))),
    ):
        best = None
        for x0 in np.percentile(x, [20, 50, 80]):
            s = least_squares(
                lambda p: p[2] / (1 + np.exp(-p[1] * (x - p[0]))) - y,
                [x0, 1.5, 0.9],
                bounds=([x.min() - 2, 0.05, 0.3], [x.max() + 2, 40.0, 1.0]),
            )
            if best is None or s.cost < best.cost:
                best = s
        rep["predictors"][name] = {
            "rss": float(2 * best.cost),
            "r2": float(1 - 2 * best.cost / ((y - y.mean()) ** 2).sum()),
            "mid": float(np.exp(best.x[0])),
            "slope": float(best.x[1]),
            "top": float(best.x[2]),
        }
    print(
        "  Predictor comparison using three-parameter logistic fits across all three conditions"
        + ";".join((f"{k} R² {v['r2']:.3f}" for k, v in rep["predictors"].items()))
    )
    rep["by_level_other"] = {
        m: {
            q: [
                float(np.mean([r[q] for r in rows if r["model"] == m and r["k"] == k]))
                for k in range(len(LV))
            ]
            for q in ("wx", "clr", "L", "ade")
        }
        for m in MD
    }
    for m in MD:
        print(
            f"  {m:2s} weather mentions "
            + " ".join((f"{x:.2f}" for x in rep["by_level_other"][m]["wx"]))
            + " | clear lane "
            + " ".join((f"{x:.2f}" for x in rep["by_level_other"][m]["clr"]))
            + " | progress "
            + " ".join((f"{x:.1f}" for x in rep["by_level_other"][m]["L"]))
        )
    L0 = {}
    for f in ["v2v3a_audit_base_refix.json"] + [
        f"{p}_audit_base_refix.json" for p in ("v3b", "v3c", "v3d", "v3e")
    ]:
        for e in json.load(open(W / f))["per_scene"]:
            if e["scene"] in S:
                L0[e["scene"]] = metrics(e["conds"]["clear"])["L"]
    rep["dL_by_level"] = {}
    for name, sel in (("near", lambda r: r["D"] < Dm), ("far", lambda r: r["D"] >= Dm)):
        rep["dL_by_level"][name] = {
            m: [
                float(
                    np.mean(
                        [
                            r["L"] - L0[r["scene"]]
                            for r in rows
                            if r["model"] == m and r["k"] == k and sel(r)
                        ]
                    )
                )
                for k in range(len(LV))
            ]
            for m in MD
        }
        for m in MD:
            print(
                f"  Planned path length relative to clear weather ({('near half' if name == 'near' else 'far half')}, {m})"
                + " ".join((f"{x:+.1f}" for x in rep["dL_by_level"][name][m]))
            )
    (W / "c1_verdict.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print("→", W / "c1_verdict.json")


if __name__ == "__main__":
    main()
