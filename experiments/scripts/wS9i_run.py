import json
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wS9h_run as H

E, D, C, S, ROOT = (H.E, H.D, H.C, H.S, H.ROOT)
OUT = ROOT / "outputs/p09i_prep"
VOUT = ROOT / "outputs/w2/p09i_verdict.json"


def sim(part):
    i, n = map(int, part.split("/"))
    X = [x for x in H.items() if x[1]["arm"] in ("orig", "g8")]
    assert len(X) == 64 + 88 + 64
    pop = D.make_pop(K=C.K_PLATOON)
    cfg = dict(D.CONFIGS_D["d_main"])
    old = (C.TTC_STAR, C.DRAC_STAR)
    rows = []
    try:
        C.TTC_STAR, C.DRAC_STAR = (D.TTC_MAIN, D.DRAC_MAIN)
        for g, m, t, v in X[i::n]:
            t, v = (np.asarray(t), np.asarray(v))
            if g == "p09f":
                k = t < 12.0 - 1e-09
                t, v = (t[k], v[k])
            rows.append(
                dict(
                    set=g,
                    **m,
                    CR=D.run_one_d({**m, "V": 20.0}, S.leader_track(t, v, ext="cut"), 20.0, pop, cfg)[
                        "CR"
                    ],
                )
            )
    finally:
        C.TTC_STAR, C.DRAC_STAR = old
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"cut_{i}of{n}.jsonl").write_text(
        "".join((json.dumps(r, ensure_ascii=False, default=float) + "\n" for r in rows))
    )
    print(part, len(rows))


def verdict():
    R = [json.loads(l) for f in sorted(OUT.glob("cut_*of*.jsonl")) for l in open(f)]
    assert len(R) == 216 == len({(r["set"], r["name"]) for r in R})
    old = {
        (k, r["name"]): r["CR"]
        for k in ("empty8", "panda")
        for r in map(json.loads, open(ROOT / f"outputs/p09e_prep/{k}_d_main_cut.jsonl"))
    }
    chk = [
        (("empty8" if r["set"] == "hj" else "panda", r["name"]), r["CR"])
        for r in R
        if r["set"] == "panda" or (r["set"] == "hj" and r["arm"] == "g8")
    ]
    bad = [k for k, c in chk if abs(old[k] - c) > 1e-12]
    print(f"Reproduced {len(chk) - len(bad)}/{len(chk)} drives")
    assert len(chk) == 120 and (not bad)
    G = lambda *g: [r for r in R if r["set"] in g]
    cr = lambda r: r["CR"]
    J = {}
    for fog in H.FOGS:
        m = lambda g: H.mat(g, fog, "orig", "g8", cr)
        for k, g in {
            "Paired H and J": [m(G("hj"))],
            "Four seeds at 12 s": [m(G("hj", "p09f"))],
            "All 19 streets": [m(G("hj", "p09f")), m(G("panda"))],
            "PandaSet": [m(G("panda"))],
        }.items():
            b = E.boot(g)
            b["interpretation"] = E.state(b)
            J[f"d_main|{fog}|Lane exit {k}"] = b
            print(
                f"{fog} {k}: {100 * b['baseline']:.2f} to {100 * b['safety_layer']:.2f}, difference {100 * b['difference']:+.2f} {np.round(100 * np.array(b['difference_ci95']), 2)}, streets {b['n_lower']}/{b['n_higher']}, p {b['sign_test_p']:.3g} {b['interpretation']}"
            )
    VOUT.write_text(json.dumps(J, ensure_ascii=False, indent=1))
    print("Saved", VOUT)


if __name__ == "__main__":
    a = sys.argv
    sim(a[a.index("--part") + 1]) if a[1] == "sim" else verdict()
