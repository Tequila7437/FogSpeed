import argparse
import glob
import json
import math
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "outputs/w2"
sys.path.insert(0, str(ROOT / "scripts"))
import wP_u1_verdict as U1

NB = 2000
VS = (20, 40, 80)
FAM = ("S", "L", "LE")


def sig(x):
    return 1.0 / (1.0 + math.exp(-x))


def auc(p, n):
    p = np.asarray(p)[:, None]
    n = np.asarray(n)[None, :]
    return float((p > n).mean() + 0.5 * (p == n).mean())


def fit_pts(t, y):
    t = np.clip(np.asarray(t, float), 1e-06, 1.0)
    y = np.asarray(y, float)
    hi = y[t >= 0.3]
    if len(hi) < 10 or hi.mean() <= 0:
        return (float("nan"), float("nan"), float("nan"))
    top = float(hi.mean())
    x = np.log(t)
    best = None
    for x0 in (math.log(0.02), math.log(0.2), math.log(0.002)):
        r = least_squares(
            lambda q: top / (1 + np.exp(-q[1] * (x - q[0]))) - y,
            [x0, 1.5],
            bounds=([math.log(0.0001), 0.05], [0.0, 40.0]),
        )
        if best is None or r.cost < best.cost:
            best = r
    return (float(np.exp(best.x[0])), float(best.x[1]), top)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    B = json.load(open(W / "x1_build.json"))
    FR = B["frames"]
    conds = B["conds"]
    lead = [x for x in FR if x["kind"] == "lead"]
    neg = [x for x in FR if x["kind"] == "neg"]
    P = {}
    for f in sorted(glob.glob(str(W / "hugsim/vqa/vqa_x1_s*.jsonl"))):
        for l in open(f):
            r = json.loads(l)
            P[int(r["tag"]), r["cond"]] = sig(r["q"]["Q1"]["score"])
    miss = [(x["f"], c) for x in FR for c in conds if (x["f"], c) not in P]
    print(f"{len(P)} query records, {len(miss)} missing", flush=True)
    if miss and (not a.partial):
        raise SystemExit("Incomplete query results")
    conds = [c for c in conds if all(((x["f"], c) in P for x in FR))]
    rep = {"conds": conds}
    O = json.load(open(U1.U / "objects.json"))
    frames = O["frames"]
    H = {}
    for c in conds:
        fpath = U1.U / "new" / f"det_{c}.json"
        if fpath.exists():
            H[c] = U1.match(frames, json.load(open(fpath)))
    haveU = [c for c in conds if c in H]
    print("Conditions with complete UniAD results", haveU, flush=True)
    FAc = {c: float(np.mean([P[x["f"], c] for x in neg])) for c in conds}
    AUC = {c: auc([P[x["f"], c] for x in lead], [P[x["f"], c] for x in neg]) for c in conds}
    rep["FA"] = FAc
    rep["AUC"] = AUC
    rep["yes_lead_clear"] = float(np.mean([P[x["f"], "clear"] > 0.5 for x in lead]))
    rep["yes_neg_clear"] = float(np.mean([P[x["f"], "clear"] > 0.5 for x in neg]))
    print(
        f"Clear weather | positive responses with a lead vehicle {rep['yes_lead_clear']:.3f}, without {rep['yes_neg_clear']:.3f}, AUC {AUC['clear']:.3f}, false alarm rate (mean probability) {FAc['clear']:.3f}"
    )
    print(
        "False alarm rate and AUC by condition"
        + " ".join((f"{c} {FAc[c]:.2f}/{AUC[c]:.2f}" for c in conds if c != "clear")),
        flush=True,
    )

    def hq(x, c, fa):
        return max(0.0, (P[x["f"], c] - fa[c]) / max(1 - fa[c], 1e-09))

    def table(lead_s, fa):
        out = []
        for x in lead_s:
            h0 = hq(x, "clear", fa)
            eq = h0 >= 0.5
            eu = (x["f"], x["o"]) in H["clear"] if "clear" in H else None
            out.append(
                {
                    "scene": x["scene"],
                    "eq": eq,
                    "eu": eu,
                    "d": x["d_obj"],
                    "f": x["f"],
                    "Q": {
                        c: min(1.0, hq(x, c, fa) / h0) if h0 > 0 else 0.0 for c in conds if c != "clear"
                    },
                    "Uh": {c: 1.0 if (x["f"], x["o"]) in H[c] else 0.0 for c in haveU if c != "clear"},
                }
            )
        return out

    def c50s(T, which):
        res = {}
        for fam in FAM:
            cs = [(f"fog{fam}_v{V}", V) for V in VS]
            if all((c in conds for c, _ in cs)):
                rows = (
                    [r for r in T if r["eq"] and r["eu"] or (which == "ownQ" and r["eq"])]
                    if which != "ownU"
                    else []
                )
                if which in ("common", "ownQ") and rows:
                    t = [math.exp(-3.912 * r["d"] / V) for r in rows for c, V in cs]
                    y = [r["Q"][c] for r in rows for c, V in cs]
                    res["Q", fam] = fit_pts(t, y) + (len(t),)
            if all((c in haveU for c, _ in cs)):
                rows = (
                    [r for r in T if r["eq"] and r["eu"] or (which == "ownU" and r["eu"])]
                    if which != "ownQ"
                    else []
                )
                if which in ("common", "ownU") and rows:
                    t = [math.exp(-3.912 * r["d"] / V) for r in rows for c, V in cs]
                    y = [r["Uh"][c] for r in rows for c, V in cs]
                    res["U", fam] = fit_pts(t, y) + (len(t),)
        return res

    T = table(lead, FAc)
    nq = sum((r["eq"] for r in T))
    print(
        f"{len(lead)} lead vehicle frames ({len({x['scene'] for x in lead})} scenes), {len(neg)} empty frames | {nq} eligible for 10B",
        end="",
    )
    if "clear" in H:
        nu = sum((bool(r["eu"]) for r in T))
        com = [r for r in T if r["eq"] and r["eu"]]
        print(f", {nu} eligible for UniAD, {len(com)} eligible for both ({len({r['scene'] for r in com})} scenes)")
        rep.update(
            {
                "n_lead": len(lead),
                "n_neg": len(neg),
                "elig_Q": nq,
                "elig_U": nu,
                "common": len(com),
                "common_scenes": len({r["scene"] for r in com}),
            }
        )
    else:
        print()
        rep.update({"n_lead": len(lead), "n_neg": len(neg), "elig_Q": nq})
    gate = bool(
        AUC["clear"] >= 0.75 and rep.get("common", 0) >= 100 and (rep.get("common_scenes", 0) >= 10)
    )
    rep["gate"] = gate
    print(
        "Eligibility check " + ("passed" if gate else "failed (check clear-weather AUC, shared frames, scene counts, and UniAD coverage)"),
        flush=True,
    )
    est = c50s(T, "common")
    rep["c50_common"] = {f"{o}|{f}": list(v) for (o, f), v in est.items()}
    for (o, f), v in sorted(est.items()):
        print(
            f"  Shared frames {('10B queries' if o == 'Q' else 'UniAD tracking')} {f} | c50 {v[0]:.4f}, slope {v[1]:.2f}, upper asymptote {v[2]:.3f}, {v[3]} observations"
        )
    ls = sorted({x["scene"] for x in lead})
    ns = sorted({x["scene"] for x in neg})
    byl = {s: [x for x in lead if x["scene"] == s] for s in ls}
    byn = {s: [x for x in neg if x["scene"] == s] for s in ns}
    rng = np.random.default_rng(2501)
    bt = []
    for _ in range(NB):
        nn = [x for i in rng.integers(0, len(ns), len(ns)) for x in byn[ns[i]]]
        fa = {c: float(np.mean([P[x["f"], c] for x in nn])) for c in conds}
        ll = [x for i in rng.integers(0, len(ls), len(ls)) for x in byl[ls[i]]]
        bt.append(c50s(table(ll, fa), "common"))

    def ratio(num, den):
        if num not in est or den not in est:
            return None
        x = np.array([b[num][0] / b[den][0] for b in bt if num in b and den in b], float)
        x = x[np.isfinite(x)]
        return {
            "ratio": est[num][0] / est[den][0],
            "ci": [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))],
            "n_boot": int(len(x)),
        }

    def cis(key):
        x = np.array([b[key][0] for b in bt if key in b], float)
        x = x[np.isfinite(x)]
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else None

    rep["ci_common"] = {f"{o}|{f}": cis((o, f)) for o, f in est}
    r1 = ratio(("U", "S"), ("Q", "S"))
    rep["X1-1"] = dict(r1, **{"pass": bool(r1["ci"][0] > 1) if gate else None}) if r1 else None
    if r1:
        print(
            f"S family c50_U/c50_Q = {r1['ratio']:.2f} [{r1['ci'][0]:.2f}, {r1['ci'][1]:.2f}] | "
            + ("not evaluated (eligibility check failed)" if not gate else "pass" if r1["ci"][0] > 1 else "fail"),
            flush=True,
        )
    print("Additional measurements")
    for o, nm in (("Q", "10B queries"), ("U", "UniAD tracking")):
        for num, den in (("L", "S"), ("LE", "L"), ("LE", "S")):
            r = ratio((o, num), (o, den))
            rep[f"{o}|{num}/{den}"] = r
            if r:
                print(
                    f"  {nm} c50({num})/c50({den}) = {r['ratio']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]"
                )
    for f in ("L", "LE"):
        r = ratio(("U", f), ("Q", f))
        rep[f"U/Q|{f}"] = r
        if r:
            print(f"  {f} family c50_U/c50_Q = {r['ratio']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]")
    for which, nm in (("ownQ", "Frames eligible for 10B"), ("ownU", "Frames eligible for UniAD")):
        e = c50s(T, which)
        rep[f"c50_{which}"] = {f"{o}|{f}": list(v) for (o, f), v in e.items()}
        print(
            f"  {nm}:"
            + ";".join((f"{o} {f} {v[0]:.4f} ({v[3]} observations)" for (o, f), v in sorted(e.items())))
        )
    if all((f"fogS_v{V}" in haveU for V in VS)) and "clear" in H:
        com = [r for r in T if r["eq"] and r["eu"]]
        edges = (1.0, 0.3, 0.1, 0.03, 0.01, 0.0)
        tab = []
        for i in range(len(edges) - 1):
            cnt = [0, 0, 0, 0]
            for r in com:
                for V in VS:
                    t = math.exp(-3.912 * r["d"] / V)
                    if not edges[i + 1] <= t < edges[i]:
                        continue
                    q = P[r["f"], f"fogS_v{V}"] > 0.5
                    u = r["Uh"][f"fogS_v{V}"] > 0.5
                    cnt[0 if q and u else 1 if q else 2 if u else 3] += 1
            tab.append(cnt)
        rep["contingency_S"] = tab
        print(
            "  Outcomes on shared S frames (both / 10B only / UniAD only / neither) by t_lead (1–0.3, 0.3–0.1, 0.1–0.03, 0.03–0.01, <0.01)"
            + " | ".join(("/".join((str(v) for v in c)) for c in tab))
        )
    (W / "x1_verdict.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float))
    print("→", W / "x1_verdict.json")


if __name__ == "__main__":
    main()
