import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import wP_sw2 as SW
import wP_fx as F

W = SW.W
SEEDS = list(range(400, 424))
NREP_MIN = 0.95
NSW = (4, 5, 6, 7, 8, 9)
NVAR = (3, 4, 5, 6, 7, 8, 9)


def load_runs():
    out = []
    for sub in SW.DIRS:
        d = W / "hugsim" / sub
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if not p.name.startswith("scene-0138_nl_S40_") or not (p / "run.json").exists():
                continue
            L = [json.loads(q) for q in open(p / "client_log.jsonl") if q.strip()]
            P = [e for e in L if e.get("kind") == "plan"]
            if not P or P[0].get("seed") is None:
                continue
            raw = open(p / "run.json", "rb").read()
            log = json.loads(raw)["log"]
            v = np.array([e["v"] for e in log])
            out.append(
                {
                    "sub": sub,
                    "name": p.name,
                    "s48": F.s48(v),
                    "md5": hashlib.md5(raw).hexdigest(),
                    "log": log,
                    "plans": P,
                }
            )
    return out


def cmd_runs():
    R = load_runs()
    assert len(R) == 64, len(R)
    R.sort(key=lambda r: r["s48"])
    S = R[:8]
    Fa = R[::-1][:8]
    out = {
        "slow": [{k: r[k] for k in ("sub", "name", "s48", "md5")} for r in S],
        "fast": [{k: r[k] for k in ("sub", "name", "s48", "md5")} for r in Fa],
    }
    (W / "rpy_runs.json").write_text(json.dumps(out, indent=1))
    print("Slow" + " ".join((f"{r['name'][-3:]} {r['s48']:.2f}" for r in S)))
    print("Fast" + " ".join((f"{r['name'][-3:]} {r['s48']:.2f}" for r in Fa)))
    print('RPY_RUNS="' + " ".join((f"{r['sub']}/{r['name']}" for r in S + Fa)) + '"')


def arcs_of(log):
    xy = np.array([[e["x"], e["y"]] for e in log])
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])


def cmd_items():
    sel = json.load(open(W / "rpy_runs.json"))
    R = {r["name"]: r for r in load_runs()}
    S = [R[q["name"]] for q in sel["slow"]]
    Fa = [R[q["name"]] for q in sel["fast"]]
    for q in sel["slow"] + sel["fast"]:
        assert R[q["name"]]["md5"] == q["md5"], q["name"]
    items = []

    def fr_rpy(r, k):
        return {"src": "rpy", "run": r["name"], "steps": [k - 3, k - 2, k - 1, k]}

    def fr_clre(r, k):
        a = arcs_of(r["log"])
        return {"src": "clre", "arcs": [round(float(a[j]), 4) for j in (k - 3, k - 2, k - 1, k)]}

    def h_pose(r, k):
        return {
            "src": "pose",
            "path": f"data/hugsim/out/{r['sub']}/{r['name']}/run.json",
            "md5": r["md5"],
            "k": k,
        }

    def add(kind, meta, fr, hist, v, seeds):
        items.append(
            {
                "id": len(items),
                "kind": kind,
                **meta,
                "fr": fr,
                "hist": hist,
                "v": float(v),
                "seeds": seeds,
            }
        )

    for r in S + Fa:
        for n, e in enumerate(r["plans"]):
            k = int(e["k"])
            assert k == 3 + 5 * n
            add(
                "rep",
                {"run": r["name"], "n": n},
                fr_rpy(r, k),
                h_pose(r, k),
                r["log"][k]["v"],
                [int(e["seed"])],
            )
    for r in S + Fa:
        for n in NVAR:
            e = r["plans"][n]
            k = int(e["k"])
            v = r["log"][k]["v"]
            bins = {"src": "bins", "bins": [int(q) for q in e["hist_bins"]]}
            add("var", {"run": r["name"], "n": n, "var": "b"}, fr_rpy(r, k), bins, v, [int(e["seed"])])
            add(
                "var",
                {"run": r["name"], "n": n, "var": "c"},
                fr_clre(r, k),
                h_pose(r, k),
                v,
                [int(e["seed"])],
            )
            add("var", {"run": r["name"], "n": n, "var": "d"}, fr_clre(r, k), bins, v, [int(e["seed"])])
    for i, (s, f) in enumerate(zip(S, Fa)):
        for n in NSW:
            k = 3 + 5 * n
            for fs, fx in (("S", s), ("F", f)):
                for hs, hx in (("S", s), ("F", f)):
                    add(
                        "swap",
                        {"pair": i, "n": n, "fsrc": fs, "hsrc": hs},
                        fr_rpy(fx, k),
                        h_pose(hx, k),
                        hx["log"][k]["v"],
                        SEEDS,
                    )
    (W / "rpy_items.json").write_text(json.dumps(items))
    C = Counter((q["kind"] for q in items))
    npb = Counter()
    [npb.update({q["kind"]: len(q["seeds"])}) for q in items]
    print(
        f"{len(items)} entries | "
        + ",".join((f"{k} with {C[k]} entries and {npb[k]} queries" for k in C))
        + f" | {sum(npb.values())} queries in total"
    )
    cum = np.cumsum([len(q["seeds"]) for q in items])
    tot = cum[-1]
    cuts = [int(np.searchsorted(cum, tot * j / 5)) for j in range(1, 5)]
    lo = 0
    for c in cuts + [len(items) - 1]:
        print(f"   Entries {lo} to {c} | {int(cum[c] - (cum[lo - 1] if lo else 0))} queries")
        lo = c + 1


def pair_stats(A, pairs, ns):
    out = []
    for i in pairs:
        g, h, fr, it = ([], [], [], [])
        for n in ns:
            for s in SEEDS:
                q = {(f, hh): A.get((i, n, f, hh, s)) for f in "SF" for hh in "SF"}
                if any((v is None for v in q.values())):
                    continue
                SS, SF_, FS, FF = (q["S", "S"], q["S", "F"], q["F", "S"], q["F", "F"])
                g.append(FF - SS)
                h.append(0.5 * (SF_ - SS + (FF - FS)))
                fr.append(0.5 * (FS - SS + (FF - SF_)))
                it.append(FF - FS - (SF_ - SS))
        out.append([np.mean(g), np.mean(h), np.mean(fr), np.mean(it)])
    return np.array(out)


def rpy1(A, pairs, ns, seed=20261250):
    P = pair_stats(A, pairs, ns)
    m = P.mean(0)
    rng = np.random.default_rng(seed)
    bs = np.array([P[rng.integers(0, len(P), len(P))].mean(0) for _ in range(2000)])
    ci = np.percentile(bs, [2.5, 97.5], axis=0)
    G, H, Fr, I = m
    rep = {
        "G": float(G),
        "H": float(H),
        "Fr": float(Fr),
        "I": float(I),
        "ci": {k: [float(ci[0, j]), float(ci[1, j])] for j, k in enumerate(("G", "H", "Fr", "I"))},
        "per_pair": P.tolist(),
    }
    rep["RPY-1"] = bool(G >= 0.3 and ci[0, 0] > 0)
    rep["RPY-1h"] = bool(H >= 0.5 * G and ci[0, 1] > 0)
    rep["RPY-1f"] = bool(Fr >= 0.5 * G and ci[0, 2] > 0)
    return rep


def gap(vals_f, vals_s):
    return float(np.mean(vals_f) - np.mean(vals_s))


def rpy2(Ra, Rd, seed=20261251):
    fa, sa = ([np.mean(Ra[r]) for r in Ra["_F"]], [np.mean(Ra[r]) for r in Ra["_S"]])
    fd, sd = ([np.mean(Rd[r]) for r in Rd["_F"]], [np.mean(Rd[r]) for r in Rd["_S"]])
    fa, sa, fd, sd = map(np.array, (fa, sa, fd, sd))
    ga, gd = (fa.mean() - sa.mean(), fd.mean() - sd.mean())
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(fa), len(fa))
        j = rng.integers(0, len(sa), len(sa))
        bs.append(fa[i].mean() - sa[j].mean() - (fd[i].mean() - sd[j].mean()))
    ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    return {
        "gap_rep": float(ga),
        "gap_d": float(gd),
        "diff": float(ga - gd),
        "ci": ci,
        "RPY-2": bool(gd <= 0.5 * ga and ci[0] > 0),
    }


def cmd_check():
    rng = np.random.default_rng(3)
    A = {}
    for i in range(8):
        for n in NSW:
            for s in SEEDS:
                for f in "SF":
                    for h in "SF":
                        A[i, n, f, h, s] = (
                            -2.0
                            + 1.0 * (h == "F")
                            + 0.6 * (f == "F")
                            + 0.4 * (h == "F" and f == "F")
                            + rng.normal(0, 0.5)
                        )
    r = rpy1(A, range(8), NSW)
    print(
        f"Synthetic data | G {r['G']:.3f} (expected 2.0), H {r['H']:.3f} (1.2), Fr {r['Fr']:.3f} (0.8), interaction {r['I']:.3f} (0.4) | checks 1 {r['RPY-1']}, 1h {r['RPY-1h']}, 1f {r['RPY-1f']}"
    )
    assert (
        abs(r["G"] - 2.0) < 0.05
        and abs(r["H"] - 1.2) < 0.05
        and (abs(r["Fr"] - 0.8) < 0.05)
        and (abs(r["I"] - 0.4) < 0.1)
        and r["RPY-1"]
        and r["RPY-1h"]
        and (not r["RPY-1f"])
    )
    A2 = {k: v - 1.0 * (k[3] == "F") + 1.0 * (k[2] == "F") for k, v in A.items()}
    r2 = rpy1(A2, range(8), NSW)
    assert r2["RPY-1f"] and (not r2["RPY-1h"]), r2
    Ra = {"_F": [f"f{i}" for i in range(8)], "_S": [f"s{i}" for i in range(8)]}
    Rd = dict(Ra)
    for i in range(8):
        Ra[f"f{i}"] = [-0.5 + rng.normal(0, 0.2)]
        Ra[f"s{i}"] = [-2.0 + rng.normal(0, 0.2)]
        Rd[f"f{i}"] = [-1.3 + rng.normal(0, 0.2)]
        Rd[f"s{i}"] = [-1.4 + rng.normal(0, 0.2)]
    q = rpy2(Ra, Rd)
    print(f"Synthetic replay | fast–slow gap {q['gap_rep']:.2f} (expected 1.5), d {q['gap_d']:.2f} (0.1) | check {q['RPY-2']}")
    assert q["RPY-2"]
    for i in range(8):
        Rd[f"f{i}"] = Ra[f"f{i}"]
        Rd[f"s{i}"] = Ra[f"s{i}"]
    assert not rpy2(Ra, Rd)["RPY-2"]
    print("Analysis self-test passed")


def kind(c):
    c = c.lower()
    return (
        "stop"
        if "stop" in c or "yield" in c
        else "curve"
        if "curve" in c
        else "junction"
        if "intersection" in c or "junction" in c
        else "keep lane"
        if c.startswith("keep lane")
        else "other"
    )


def cmd_verdict():
    raw = open(W / "rpy_items.json", "rb").read()
    assert hashlib.md5(raw).hexdigest().startswith("29bd76ab42c0de85"), "The replay manifest does not match the reference checksum"
    items = {q["id"]: q for q in json.loads(raw)}
    sel = json.load(open(W / "rpy_runs.json"))
    R = {r["name"]: r for r in load_runs()}
    bad = []
    for q in sel["slow"] + sel["fast"]:
        fp = W / "clrpy" / q["name"] / "rpy.json"
        if not fp.exists():
            bad.append(f"Missing rpy.json for {q['name']}")
            continue
        z = json.load(open(fp))
        if (
            z.get("outcome") != "done"
            or z.get("n_mis") != 0
            or (not z.get("scenario_same"))
            or (z.get("steps") != len(R[q["name"]]["log"]))
        ):
            bad.append(
                f"{q['name']} outcome {z.get('outcome')} n_mis {z.get('n_mis')} scenario {z.get('scenario_same')} step {z.get('steps')}"
            )
    print("Replay verification" + ("all 16 runs passed" if not bad else "failed " + ";".join(bad)))
    P = {}
    ndup = 0
    for fp in [W / f"rpy_probe_{t}.jsonl" for t in "abcde"]:
        if not fp.exists():
            continue
        for q in open(fp):
            if not q.strip():
                continue
            r = json.loads(q)
            k = (r["id"], r["seed"])
            if k in P:
                ndup += 1
                assert all((P[k][x] == r[x] for x in ("traj", "ap", "coc"))), f"Conflicting records for the same query {k}"
            P[k] = r
    need = {(q["id"], int(s)) for q in items.values() for s in q["seeds"]}
    miss = need - set(P)
    print(f"{len(P)} queries (expected {len(need)}, missing {len(miss)}, identical duplicates {ndup})")
    rep = {"n_probe": len(P), "n_need": len(need), "n_dup": ndup, "replay_bad": bad}
    if bad or miss:
        mk = Counter((items[i]["kind"] for i, _ in miss))
        print(
            "Skipping the comparison: "
            + ("replay verification failed. " if bad else "")
            + ("missing " + ",".join((f"{k} {v}" for k, v in mk.items())) if miss else "")
        )
        (W / "rpy_verdict.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
        return
    eq = []
    apd = []
    coc_eq = []
    for q in items.values():
        if q["kind"] != "rep":
            continue
        e = R[q["run"]]["plans"][q["n"]]
        r = P.get((q["id"], int(e["seed"])))
        if r is None:
            continue
        eq.append(r["traj"] == e["traj"])
        coc_eq.append(r["coc"] == e["coc"])
        apd.append(abs(r["ap"] - e["ap_mean"]))
    rep["rep"] = {
        "n": len(eq),
        "traj_same": float(np.mean(eq)),
        "coc_same": float(np.mean(coc_eq)),
        "ap_absdiff_max": float(np.max(apd)),
    }
    rep["RPY-0"] = bool(len(eq) == 256 and np.mean(eq) >= NREP_MIN)
    print(
        f"Replay across {len(eq)} plans | trajectory agreement {np.mean(eq):.3f}, reasoning agreement {np.mean(coc_eq):.3f}, maximum difference in a_p {np.max(apd):.4f} | {('pass' if rep['RPY-0'] else 'fail')}"
    )
    A = {}
    stop = {}
    for q in items.values():
        if q["kind"] != "swap":
            continue
        for s in q["seeds"]:
            r = P.get((q["id"], s))
            if r is not None:
                A[q["pair"], q["n"], q["fsrc"], q["hsrc"], s] = r["ap"]
                stop.setdefault((q["fsrc"], q["hsrc"]), []).append(r["ap"] <= -q["v"] / 3.0)
    r1 = rpy1(A, range(8), NSW)
    rep["swap"] = r1
    act = []
    for i, (s, f) in enumerate(zip(sel["slow"], sel["fast"])):
        act.append(
            np.mean(
                [R[f["name"]]["plans"][n]["ap_mean"] - R[s["name"]]["plans"][n]["ap_mean"] for n in NSW]
            )
        )
    rep["swap"]["actual_seed_gap"] = float(np.mean(act))
    rep["swap"]["stopfrac"] = {f"{k[0]}{k[1]}": float(np.mean(v)) for k, v in stop.items()}
    rep["swap"]["by_n"] = {
        str(n): {k: v for k, v in rpy1(A, range(8), (n,)).items() if k in ("G", "H", "Fr", "I")}
        for n in NSW
    }
    print(
        f"G {r1['G']:+.3f} [{r1['ci']['G'][0]:+.3f}, {r1['ci']['G'][1]:+.3f}], H {r1['H']:+.3f} [{r1['ci']['H'][0]:+.3f}, {r1['ci']['H'][1]:+.3f}], Fr {r1['Fr']:+.3f} [{r1['ci']['Fr'][0]:+.3f}, {r1['ci']['Fr'][1]:+.3f}], interaction {r1['I']:+.3f} | original closed-loop gap {np.mean(act):+.3f} | tests 1 {('pass' if r1['RPY-1'] else 'fail')}, 1h {('pass' if r1['RPY-1h'] else 'fail')}, 1f {('pass' if r1['RPY-1f'] else 'fail')}"
    )
    for n, d in rep["swap"]["by_n"].items():
        print(f"   Plan {n} | G {d['G']:+.3f} H {d['H']:+.3f} Fr {d['Fr']:+.3f} interaction {d['I']:+.3f}")
    print(
        "   Fraction of plans that stop by image and history"
        + " ".join((f"{k} {v:.2f}" for k, v in sorted(rep["swap"]["stopfrac"].items())))
    )
    V = {"rep": {}, "b": {}, "c": {}, "d": {}}
    for q in items.values():
        if q["kind"] == "rep" and q["n"] in NVAR:
            r = P.get((q["id"], q["seeds"][0]))
            if r is not None:
                V["rep"].setdefault(q["run"], []).append(r["ap"])
        if q["kind"] == "var":
            r = P.get((q["id"], q["seeds"][0]))
            if r is not None:
                V[q["var"]].setdefault(q["run"], []).append(r["ap"])
    for k in V:
        V[k]["_S"] = [s["name"] for s in sel["slow"]]
        V[k]["_F"] = [f["name"] for f in sel["fast"]]
    r2 = rpy2(V["rep"], V["d"])
    rep["var"] = r2
    rep["var"]["gap_b"] = rpy2(V["rep"], V["b"])["gap_d"]
    rep["var"]["gap_c"] = rpy2(V["rep"], V["c"])["gap_d"]
    print(
        f"Fast minus slow over plans 3 to 9 | rep {r2['gap_rep']:+.3f}, d {r2['gap_d']:+.3f}, difference {r2['diff']:+.3f} [{r2['ci'][0]:+.3f}, {r2['ci'][1]:+.3f}] | {('pass' if r2['RPY-2'] else 'fail')} | b {rep['var']['gap_b']:+.3f}, c {rep['var']['gap_c']:+.3f}"
    )
    K = {}
    for q in items.values():
        if q["kind"] != "swap":
            continue
        for s in q["seeds"]:
            r = P.get((q["id"], s))
            if r is not None:
                K.setdefault(q["fsrc"] + q["hsrc"], Counter())[kind(r["coc"])] += 1
    rep["kinds"] = {k: {a: b / sum(c.values()) for a, b in c.items()} for k, c in K.items()}
    for k, c in sorted(rep["kinds"].items()):
        print(
            f"   Reasoning category {k}"
            + " ".join((f"{a} {b:.2f}" for a, b in sorted(c.items(), key=lambda t: -t[1])))
        )
    (W / "rpy_verdict.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"runs": cmd_runs, "items": cmd_items, "check": cmd_check, "verdict": cmd_verdict}[sys.argv[1]]()
