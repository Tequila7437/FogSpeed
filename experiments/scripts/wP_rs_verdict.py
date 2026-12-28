import argparse
import glob
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "outputs/w2"
sys.path.insert(0, str(ROOT / "scripts"))
import wP_x2_verdict as X

VS = (20, 40, 80)
FAMS = ("S", "L", "F2", "LF2")
MODELS = (
    ("cosmosr2", "Cosmos-Reason2-8B"),
    ("qwen3vl8b", "Qwen3-VL-8B"),
    ("internvl3", "InternVL3-8B"),
    ("llava16", "LLaVA-v1.6-Mistral-7B"),
)
G = {}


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


def loadP(files, rename=None):
    P = {}
    for f in files:
        for l in open(f):
            r = json.loads(l)
            c = r["cond"]
            c = rename(c) if rename else c
            P[int(r["tag"]), c] = X.sig(r["q"]["Q1"]["score"])
    return P


def estimates(lead_s, neg_s):
    res = {}
    for o, P in G["obs"].items():
        fa = {c: float(np.mean([P[x["f"], c] for x in neg_s])) for c in G["conds"]}
        T = X.table(P, lead_s, fa, G["conds"])
        own = [r for r in T if r["e"]]
        res[o] = tuple((X.c50_of(own, f) for f in FAMS)) + (len(own), len({r["scene"] for r in own}))
    return res


def one_boot(i):
    rng = np.random.default_rng([3061, i])
    ns, ls = (G["ns"], G["ls"])
    nn = [x for j in rng.integers(0, len(ns), len(ns)) for x in G["byn"][ns[j]]]
    ll = [x for j in rng.integers(0, len(ls), len(ls)) for x in G["byl"][ls[j]]]
    return estimates(ll, nn)


def cmd_vlm(a):
    B = json.load(open(W / "x1_build.json"))
    FR = B["frames"]
    lead = [x for x in FR if x["kind"] == "lead"]
    neg = [x for x in FR if x["kind"] == "neg"]
    conds = ["clear"] + [f"fog{f}_v{V}" for f in FAMS for V in VS]
    need = {(x["f"], c) for x in FR for c in conds}
    obs = {}
    names = {"10B": "Alpamayo 1.5 10B"}
    P = loadP(sorted(glob.glob(str(W / "hugsim/vqa/vqa_x1_s*.jsonl"))))
    if (W / "x3_vqa_10b.jsonl").exists():
        P.update(loadP([W / "x3_vqa_10b.jsonl"], lambda c: c.replace("F2u_v", "fogF2_v")))
    if (W / "rs_vqa_10b.jsonl").exists():
        P.update(loadP([W / "rs_vqa_10b.jsonl"], lambda c: c.replace("LF2u_v", "fogLF2_v")))
    if need <= set(P):
        obs["10B"] = P
    else:
        print(f"[10B] Incomplete results ({len(need & set(P))}/{len(need)}), skipping the comparison")
    for key, name in MODELS:
        fs = (
            sorted(glob.glob(str(W / "hugsim/vqa" / f"x2_{key}_s*.jsonl")))
            + sorted(glob.glob(str(W / "hugsim/vqa" / f"x3_{key}.jsonl")))
            + sorted(glob.glob(str(W / "hugsim/vqa" / f"rs_{key}.jsonl")))
        )
        P = loadP(fs)
        if need <= set(P):
            obs[key] = P
            names[key] = name
        else:
            print(f"[{name}] Incomplete results ({len(need & set(P))}/{len(need)}), skipping the comparison")
    if not obs:
        raise SystemExit("No observer has complete results")
    ls = sorted({x["scene"] for x in lead})
    ns = sorted({x["scene"] for x in neg})
    G.update(
        {
            "obs": obs,
            "conds": conds,
            "ls": ls,
            "ns": ns,
            "byl": {s: [x for x in lead if x["scene"] == s] for s in ls},
            "byn": {s: [x for x in neg if x["scene"] == s] for s in ns},
        }
    )
    est = estimates(lead, neg)
    with Pool(a.jobs) as pool:
        bt = pool.map(one_boot, range(a.nb), chunksize=10)
    rep = {}
    for o, P in obs.items():
        cS, cL, cF, cLF, n, nsc = est[o]
        A = X.auc([P[x["f"], "clear"] for x in lead], [P[x["f"], "clear"] for x in neg])
        gate = bool(A >= 0.75 and n >= 100 and (nsc >= 10))

        def stat(fn):
            return (fn(*est[o][:4]), X.ci([fn(*b[o][:4]) for b in bt]))

        RL, cRL = stat(lambda s, l, f, lf: l / s)
        RF, cRF = stat(lambda s, l, f, lf: f / s)
        RLF, cRLF = stat(lambda s, l, f, lf: lf / s)
        m, cm = stat(lambda s, l, f, lf: lf * s / (l * f))
        k, ck = stat(lambda s, l, f, lf: X.kappa(lf))
        cc = {f: X.ci([b[o][i] for b in bt]) for i, f in enumerate(FAMS)}
        fa = [float(np.mean([P[x["f"], f"fogLF2_v{V}"] for x in neg])) for V in VS]
        rep[o] = {
            "name": names[o],
            "auc_clear": A,
            "elig": n,
            "elig_scenes": nsc,
            "gate": gate,
            "c50": dict(zip(FAMS, (cS, cL, cF, cLF))),
            "c50_ci": cc,
            "kappa": {f: X.kappa(c) for f, c in zip(FAMS, (cS, cL, cF, cLF))},
            "R_L": [RL, cRL],
            "R_F2": [RF, cRF],
            "R_LF2": [RLF, cRLF],
            "m": [m, cm],
            "kappa_LF2_ci": ck,
            "FA_LF2": fa,
            "read_m": read_m(*cm) if gate else None,
        }
        print(f"{names[o]} | {n} eligible frames across {nsc} scenes | eligibility check {('passed' if gate else 'failed')}")
        print(
            "   c50(κ):"
            + ",".join(
                (
                    f"{f} {c:.4f} [{cc[f][0]:.4f}, {cc[f][1]:.4f}](κ {X.kappa(c):.2f})"
                    for f, c in zip(FAMS, (cS, cL, cF, cLF))
                )
            )
        )
        print(
            f"   R_L {RL:.2f} [{cRL[0]:.2f}, {cRL[1]:.2f}], R_F2 {RF:.2f} [{cRF[0]:.2f}, {cRF[1]:.2f}], R_LF2 {RLF:.2f} [{cRLF[0]:.2f}, {cRLF[1]:.2f}], product {RL * RF:.2f} | interaction ratio m {m:.2f} [{cm[0]:.2f}, {cm[1]:.2f}] ({(read_m(*cm) if gate else 'not evaluated')}) | κ(LF2) {k:.2f} [{ck[1]:.2f}, {ck[0]:.2f}] | LF2 false alarm rate "
            + " ".join((f"{x:.3f}" for x in fa))
        )
    if "10B" in rep:
        r = rep["10B"]
        k = r["kappa"]["LF2"]
        v2 = "within the real fog range in the chamber" if 0.49 <= k <= 0.73 else "above the real fog range" if k > 0.73 else "below the real fog range"
        r["RS-1"] = r["read_m"]
        r["RS-2"] = v2
        print(
            f"10B interaction ratio m = {r['m'][0]:.2f} [{r['m'][1][0]:.2f}, {r['m'][1][1]:.2f}] ({r['read_m']}) | κ(LF2) = {k:.2f} ({v2})"
        )
    (W / "rs_verdict_vlm.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float))
    print("→", W / "rs_verdict_vlm.json")


def cmd_uniad(a):
    import wP_u1_verdict as U1

    O = json.load(open(U1.U / "objects.json"))
    objs, frames = (O["rows"], O["frames"])
    SC = sorted({r["scene"] for r in objs})
    D = {"S": U1.U / "new", "L": U1.U / "new", "F2": U1.U / "u2", "LF2": U1.U / "rs"}
    rep = {}
    det_clear = U1.load_det(U1.U / "new", "clear")
    hc = U1.match(frames, det_clear)
    DET = {(f, V): U1.load_det(D[f], f"fog{f}_v{V}") for f in FAMS for V in VS}
    H = {k: U1.match(frames, d) for k, d in DET.items()}
    SER = {f: [x for V in VS for x in U1.series(objs, hc, H[f, V], V)] for f in FAMS}
    ST = {}
    for i, f in enumerate(FAMS):
        ST[f] = U1.report_family(f, SER[f], 3070 + i, rep, SC)
    est, bR = U1.boot_multi(
        ST,
        lambda cur: (
            cur["L"][0] / cur["S"][0],
            cur["F2"][0] / cur["S"][0],
            cur["LF2"][0] / cur["S"][0],
            cur["LF2"][0] * cur["S"][0] / (cur["L"][0] * cur["F2"][0]),
            X.kappa(cur["LF2"][0]),
        ),
        3062,
        SC,
    )
    c = {f: est[f][0] for f in FAMS}
    RL, RF, RLF = (c["L"] / c["S"], c["F2"] / c["S"], c["LF2"] / c["S"])
    m = RLF / (RL * RF)
    ci = [U1.ci(bR[:, j]) for j in range(5)]
    v3 = read_m(*ci[3])
    rep["RS"] = {
        "c50": c,
        "kappa": {f: X.kappa(v) for f, v in c.items()},
        "R_L": [RL, ci[0]],
        "R_F2": [RF, ci[1]],
        "R_LF2": [RLF, ci[2]],
        "m": [m, ci[3]],
        "kappa_LF2_ci": ci[4],
        "RS-3": v3,
    }
    print(
        f"R_L {RL:.2f} [{ci[0][0]:.2f}, {ci[0][1]:.2f}], R_F2 {RF:.2f} [{ci[1][0]:.2f}, {ci[1][1]:.2f}], R_LF2 {RLF:.2f} [{ci[2][0]:.2f}, {ci[2][1]:.2f}], product {RL * RF:.2f}"
    )
    print(
        f"UniAD interaction ratio m = {m:.2f} [{ci[3][0]:.2f}, {ci[3][1]:.2f}] ({v3}) | κ "
        + ",".join((f"{f} {X.kappa(v):.2f}" for f, v in c.items()))
        + f" | interval for κ(LF2) [{ci[4][0]:.2f}, {ci[4][1]:.2f}]"
    )
    print("Additional measurements")
    for V in VS:
        print(
            f"  V {V}:"
            + " ".join(
                (
                    f"{f} retention among eligible pairs {np.mean([x[1] for x in U1.series(objs, hc, H[f, V], V)]):.3f}, tracks {sum((len(d['trk']) for d in DET[f, V]))} | "
                    for f in FAMS
                )
            )
        )
    L2 = {
        "clear": U1.l2_by_scene(frames, det_clear),
        **{f"{f}_v{V}": U1.l2_by_scene(frames, DET[f, V]) for f in FAMS for V in VS},
    }
    sc = sorted(set.intersection(*[set(v) for v in L2.values()]))
    rep["plan"] = {k: float(np.mean([v[s] for s in sc])) for k, v in L2.items()}
    print(
        "  3 s planning L2 error | clear "
        + f"{rep['plan']['clear']:.3f};"
        + ";".join(
            (f"V {V}:" + " ".join((f"{f} {rep['plan'][f'{f}_v{V}']:.3f}" for f in FAMS)) for V in VS)
        )
    )
    B = json.load(open(W / "x1_build.json"))
    FR = B["frames"]
    lead = [x for x in FR if x["kind"] == "lead"]
    neg = [x for x in FR if x["kind"] == "neg"]
    P = loadP(sorted(glob.glob(str(W / "hugsim/vqa/vqa_x1_s*.jsonl"))))
    if (W / "x3_vqa_10b.jsonl").exists():
        P.update(loadP([W / "x3_vqa_10b.jsonl"], lambda c: c.replace("F2u_v", "fogF2_v")))
    if (W / "rs_vqa_10b.jsonl").exists():
        P.update(loadP([W / "rs_vqa_10b.jsonl"], lambda c: c.replace("LF2u_v", "fogLF2_v")))

    def pair(lead_s, neg_s, fam):
        cs = [f"fog{fam}_v{V}" for V in VS]
        fa = {c: float(np.mean([P[x["f"], c] for x in neg_s])) for c in ["clear"] + cs}
        tq, yq, tu, yu = ([], [], [], [])
        for x in lead_s:
            h0 = max(0.0, (P[x["f"], "clear"] - fa["clear"]) / max(1 - fa["clear"], 1e-09))
            if h0 < 0.5 or (x["f"], x["o"]) not in hc:
                continue
            for V in VS:
                c = f"fog{fam}_v{V}"
                t = math.exp(-3.912 * x["d_obj"] / V)
                h = max(0.0, (P[x["f"], c] - fa[c]) / max(1 - fa[c], 1e-09))
                tq.append(t)
                yq.append(min(1.0, h / h0))
                tu.append(t)
                yu.append(1.0 if (x["f"], x["o"]) in H[fam, V] else 0.0)
        return (X.fit_pts(tq, yq)[0], X.fit_pts(tu, yu)[0], len(tq) // 3)

    ls = sorted({x["scene"] for x in lead})
    ns = sorted({x["scene"] for x in neg})
    byl = {s: [x for x in lead if x["scene"] == s] for s in ls}
    byn = {s: [x for x in neg if x["scene"] == s] for s in ns}
    for fam in FAMS:
        if not all(((x["f"], f"fog{fam}_v{V}") in P for x in FR for V in VS)):
            print(f"  Shared frames {fam} | skipping incomplete 10B results")
            continue
        cq, cu, n = pair(lead, neg, fam)
        rng = np.random.default_rng(3063)
        bt = []
        for _ in range(1000):
            ll = [x for j in rng.integers(0, len(ls), len(ls)) for x in byl[ls[j]]]
            nn = [x for j in rng.integers(0, len(ns), len(ns)) for x in byn[ns[j]]]
            q, u, _ = pair(ll, nn, fam)
            bt.append(u / q)
        cc = X.ci(bt)
        rep[f"X1|{fam}"] = {"c50_Q": cq, "c50_U": cu, "ratio": cu / cq, "ci": cc, "n": n}
        print(
            f"  Shared frames ({n} frames) {fam} | 10B queries {cq:.4f}, UniAD tracking {cu:.4f}, ratio {cu / cq:.1f} [{cc[0]:.1f}, {cc[1]:.1f}]"
        )
    (W / "rs_verdict_uniad.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=1, default=float)
    )
    print("→", W / "rs_verdict_uniad.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("vlm", "uniad"))
    ap.add_argument("--nb", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    (cmd_vlm if a.cmd == "vlm" else cmd_uniad)(a)


if __name__ == "__main__":
    main()
