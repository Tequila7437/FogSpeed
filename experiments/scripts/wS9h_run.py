import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import wS9f_run as F

E, D, C, S, B9, HUG = (F.E, F.D, F.C, F.S, F.B9, F.HUG)
OUT = ROOT / "outputs/p09h_prep"
VOUT = ROOT / "outputs/w2/p09h_verdict.json"
FOGS = ("S20", "LF20")
BRAKE = 8.0
SEEDS = {"H": 7042, "J": 8042}


def crash_stop(t, v, outcome, brake=BRAKE, dt=0.1):
    t, v = (np.asarray(t, float), np.asarray(v, float))
    if outcome not in E.LAT:
        return (t, v)
    n = int(np.ceil(v[-1] / (brake * dt))) + 1
    k = np.arange(1, n + 1)
    return (
        np.concatenate([t, t[-1] + k * dt]),
        np.concatenate([v, np.maximum(0.0, v[-1] - brake * dt * k)]),
    )


def load_hj():
    out, bad = ([], [])
    for sc in B9.EMPTY8:
        for fog in FOGS:
            for s in "HJ":
                full = sc if str(sc).startswith("scene-") else f"scene-{sc}"
                n = f"{full}_nl_{fog}_{s}_orig"
                p = HUG / "clr5e26" / n / "run.json"
                r = json.load(open(p))
                r0 = json.load(open(HUG / "clp45" / f"{full}_nl_{fog}_F_orig" / "run.json"))
                e = []
                for k in (
                    "max_time",
                    "stop_hold",
                    "dt",
                    "fog_v",
                    "fog_model",
                    "fluct",
                    "dehaze",
                    "jpeg",
                    "ctrl",
                    "a_max",
                    "scenario",
                ):
                    if r.get(k) != r0.get(k):
                        e.append((k, r0.get(k), r.get(k)))
                if Path(r["client"]).name != Path(r0["client"]).name:
                    e.append(("client", r0["client"], r["client"]))
                q, q0 = (F.req(HUG / "clr5e26" / n), F.req(HUG / "clp45" / f"{full}_nl_{fog}_F_orig"))
                if q["seed"] != SEEDS[s]:
                    e.append(("seed", q["seed"]))
                e += [
                    (k, q0.get(k), q.get(k))
                    for k in set(q) | set(q0)
                    if k not in ("seed", "out", "k", "kind") and q.get(k, 0) != q0.get(k, 0)
                ]
                if r["outcome"] in (None, "error", "client_none") or [x["k"] for x in r["log"]] != list(
                    range(len(r["log"]))
                ):
                    e.append(("Unexpected outcome or step sequence", r["outcome"]))
                if e:
                    bad.append((n, e))
                d = C.load_hug_run(p)
                out.append(
                    (
                        dict(
                            name=n,
                            scene=full,
                            seed=s,
                            fog=fog,
                            arm="orig",
                            outcome=r["outcome"],
                            t_end=d["t_end"],
                            v_end=d["v_end"],
                        ),
                        d["t"],
                        d["v"],
                    )
                )
    return (out, bad)


def items():
    hj, bad = load_hj()
    if bad or len(hj) != 32:
        raise SystemExit(f"Input check failed: {len(hj)} {bad[:3]}")
    X = [("hj", *x) for x in hj]
    g8, b2 = D.leader_runs(("G8",) if "G8" in E.ARMS else E.ARMS, E.FOGS, B9.EMPTY8)
    X += [
        (
            "hj",
            {
                **{k: m[k] for k in ("name", "seed", "fog", "outcome", "t_end", "v_end")},
                "arm": "g8",
                "scene": m["scene"] if str(m["scene"]).startswith("scene-") else f"scene-{m['scene']}",
            },
            t,
            v,
        )
        for m, t, v in g8
        if m["arm"] == "g8"
    ]
    pd, b3 = E.load_panda()
    X += [
        (
            "panda",
            {k: m[k] for k in ("name", "scene", "seed", "fog", "arm", "outcome", "t_end", "v_end")},
            t,
            v,
        )
        for m, t, v in pd
    ]
    for n in F.names("p09f"):
        p = HUG / "clp09f" / n / "run.json"
        d = C.load_hug_run(p)
        sc, _, fog, s, arm = n.split("_")
        X.append(
            (
                "p09f",
                dict(
                    name=n,
                    scene=sc,
                    seed=s,
                    fog=fog,
                    arm=arm,
                    outcome=d["outcome"],
                    t_end=d["t_end"],
                    v_end=d["v_end"],
                ),
                d["t"],
                d["v"],
            )
        )
    c = {k: sum((x[0] == k for x in X)) for k in ("hj", "panda", "p09f")}
    if b2 or b3 or c != dict(hj=64, panda=88, p09f=128):
        raise SystemExit(f"Input check failed: {c} {b2[:2]} {b3[:2]}")
    return X


def sim(config):
    X = items()
    pop = D.make_pop(K=C.K_PLATOON)
    cfg = dict(D.CONFIGS_D[config])
    old = (C.TTC_STAR, C.DRAC_STAR)
    rows = []
    t0 = time.time()
    try:
        C.TTC_STAR, C.DRAC_STAR = (D.TTC_MAIN, D.DRAC_MAIN)
        for g, m, t, v in X:
            mm = {**m, "V": 20.0}
            run = lambda a, b: D.run_one_d(mm, S.leader_track(a, b, ext="hold"), 20.0, pop, cfg)["CR"]
            ts, vs = crash_stop(t, v, m["outcome"])
            r = dict(set=g, config=config, **m, CR=run(t, v))
            r["CR_stop"] = run(ts, vs) if m["outcome"] in E.LAT else r["CR"]
            if g == "p09f":
                k = np.asarray(t) < 12.0 - 1e-09
                r["CR_12"] = run(np.asarray(t)[k], np.asarray(v)[k])
            rows.append(r)
    finally:
        C.TTC_STAR, C.DRAC_STAR = old
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{config}.jsonl").write_text(
        "".join((json.dumps(x, ensure_ascii=False, default=float) + "\n" for x in rows))
    )
    print(config, len(rows), f"{time.time() - t0:.0f} s")


def mat(R, fog, a, b, key):
    M = []
    for s in sorted({r["scene"] for r in R}):
        q = {
            x: {r["seed"]: key(r) for r in R if r["scene"] == s and r["fog"] == fog and (r["arm"] == x)}
            for x in (a, b)
        }
        assert q[a] and set(q[a]) == set(q[b]), (s, fog, {k: sorted(v) for k, v in q.items()})
        M.append([np.mean(list(q[a].values())), np.mean(list(q[b].values()))])
    return np.array(M)


def verdict():
    J = {}
    for c in ("d_main", "d_nowarm"):
        R = [json.loads(l) for l in open(OUT / f"{c}.jsonl")]
        G = lambda g: [r for r in R if r["set"] == g]
        assert len(R) == 280 == len({(r["set"], r["name"]) for r in R})
        old = {
            json.loads(l)["name"]: json.loads(l)
            for l in open(ROOT / f"outputs/p09d_prep/sub8_{c}_ttc1.5_drac3.4.jsonl")
        }
        bad = [
            r["name"]
            for r in G("hj")
            if r["arm"] == "g8" and abs(old[r["name"]]["CR"] - r["CR"]) > 1e-12
        ]
        n = sum((r["arm"] == "g8" for r in G("hj")))
        pf = {
            r["name"]: r
            for f in sorted((ROOT / "outputs/p09f_prep").glob(f"{c}_*of*.jsonl"))
            for r in map(json.loads, open(f))
        }
        bf = [
            r["name"]
            for r in G("p09f")
            if pf[r["name"]]["CR"] != r["CR"] or pf[r["name"]]["CR_12"] != r["CR_12"]
        ]
        pe = {
            json.loads(l)["name"]: json.loads(l)
            for l in open(ROOT / f"outputs/p09e_prep/panda_{c}_hold.jsonl")
        }
        be = [r["name"] for r in G("panda") if pe[r["name"]]["CR"] != r["CR"]]
        print(
            f"{c} replication: layer {n - len(bad)}/{n}, full routes {128 - len(bf)}/128, PandaSet {88 - len(be)}/88"
        )
        assert not bad and (not bf) and (not be) and (n == 32)
        four = G("hj") + [r for r in G("p09f") if r["arm"] in ("orig", "g8")]
        h = lambda r: r["CR_12"] if r["set"] == "p09f" else r["CR"]
        cr, st = (lambda r: r["CR"], lambda r: r["CR_stop"])
        for fog in FOGS:
            T = {
                "Paired H and J (primary)": [mat(G("hj"), fog, "orig", "g8", cr)],
                "Four seeds at 12 s": [mat(four, fog, "orig", "g8", h)],
                "All 19 streets": [mat(four, fog, "orig", "g8", h), mat(G("panda"), fog, "orig", "g8", cr)],
                "Brake to rest, H and J": [mat(G("hj"), fog, "orig", "g8", st)],
                "Brake to rest, full routes": [mat(G("p09f"), fog, "orig", "g8", st)],
                "Brake to rest, PandaSet": [mat(G("panda"), fog, "orig", "g8", st)],
                "Layer minus combined intervention, full routes": [mat(G("p09f"), fog, "capclamp49", "g8", cr)],
                "Brake to rest, layer minus combined intervention, full routes": [mat(G("p09f"), fog, "capclamp49", "g8", st)],
            }
            for k, g in T.items():
                b = E.boot(g)
                b["interpretation"] = E.state(b)
                J[f"{c}|{fog}|{k}"] = b
                print(
                    f"{c} {fog} {k}: {100 * b['baseline']:.1f} to {100 * b['safety_layer']:.1f}, difference {100 * b['difference']:+.1f} {np.round(100 * np.array(b['difference_ci95']), 1)}, streets {b['n_lower']}/{b['n_higher']}, p {b['sign_test_p']:.3g} {b['interpretation']}"
                )
        if c == "d_main":
            z = [J[f"d_main|{f}|Paired H and J (primary)"]["interpretation"] for f in FOGS]
            J["P9H-1"] = (
                "reversed" if "higher" in z else {2: "pass", 1: "partial", 0: "inconclusive"}[z.count("lower")]
            )
            J["lateral failure"] = {
                f"{g}|{f}|{a}": f"{sum((r['outcome'] in E.LAT for r in G(g) if r['fog'] == f and r['arm'] == a))}/{sum((r['fog'] == f and r['arm'] == a for r in G(g)))}"
                for g in ("hj", "panda", "p09f")
                for f in FOGS
                for a in ("orig", "capclamp49", "g8")
                if any((r["arm"] == a for r in G(g)))
            }
    print("(P9H-1)", J["P9H-1"])
    print(J["lateral failure"])
    VOUT.write_text(json.dumps(J, ensure_ascii=False, indent=1))
    print("Saved", VOUT)


def selftest():
    t = np.arange(120) * 0.1
    v = np.full(120, 4.0)
    a, b = crash_stop(t, v, "timeout")
    assert len(a) == 120 and (b == v).all()
    a, b = crash_stop(t, v, "collision_background")
    assert (
        b[-1] == 0
        and (np.diff(b) >= -0.8 - 1e-09).all()
        and np.allclose(np.diff(a), 0.1)
        and (abs(b[120:].sum() * 0.1 - 4 * 4 / 16) < 0.25)
    )
    pop = D.make_pop(K=20)
    cfg = dict(D.CONFIGS_D["d_nowarm"])
    cr = lambda x, y: D.run_one_d(
        dict(name="x", V=20.0), S.leader_track(x, y, ext="hold"), 20.0, pop, cfg
    )["CR"]
    hi, lo = (cr(a, b), cr(t, v))
    assert hi > lo, (hi, lo)
    R = [
        dict(
            scene=s,
            seed=q,
            fog="S20",
            arm=m,
            CR=(0.3 if m == "orig" else 0.1) + (0.2 if s == "a" else 0),
        )
        for s in "ab"
        for q in "HJ"
        for m in ("orig", "g8")
    ]
    M = mat(R, "S20", "orig", "g8", lambda r: r["CR"])
    assert np.allclose(M, [[0.5, 0.3], [0.3, 0.1]]) and E.state(E.boot([M])) == "lower"
    try:
        mat(
            [r for r in R if not (r["arm"] == "g8" and r["seed"] == "J")],
            "S20",
            "orig",
            "g8",
            lambda r: r["CR"],
        )
        raise SystemExit("Unmatched seeds were accepted")
    except AssertionError:
        pass
    print(f"Follower tests passed: braking raised the conflict rate from {lo:.3f} to {hi:.3f}. Paired means, direction and seed checks passed.")


if __name__ == "__main__":
    a = sys.argv
    {"selftest": selftest, "verdict": verdict, "sim": lambda: sim(a[a.index("--config") + 1])}[a[1]]()
