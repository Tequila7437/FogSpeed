import json
import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wS9_common as C
import wS9_sim as S


def static_track(x_lead, v_lead=0.0, horizon=60.0, dt=C.DT):
    tg = np.arange(0.0, horizon + 1e-09, dt)
    v = np.full_like(tg, v_lead)
    x = x_lead + v_lead * tg
    return (tg, v, x, np.ones_like(tg, bool))


def one(u, R, tau, bmax, model="acc"):
    fp = dict(v0=np.array([[u]]), tau=np.array([[tau]]), bmax=np.array([[bmax]]), rvis=np.array([[R]]))
    tr = static_track(100.0)
    o = S.simulate(tr, fp, s_init=40.0, v_init=u, model=model)
    return bool(o["collided"][0, 0])


def main():
    out = {}
    ok, n, bad = (0, 0, [])
    for model in ("acc", "idm"):
        for u in (4.0, 6.0, 8.0, 10.0):
            for R in (8.0, 12.0, 17.5, 30.0):
                for tau in (0.8, 1.2, 2.0):
                    for bmax in (3.4, 5.4, 7.0):
                        rem = R - u * tau
                        need = math.inf if rem <= 0 else u * u / (2 * rem)
                        if abs(need / bmax - 1) < 0.15:
                            continue
                        pred = need > bmax
                        got = one(u, R, tau, bmax, model)
                        n += 1
                        ok += pred == got
                        if pred != got:
                            bad.append((model, u, R, tau, bmax, round(need, 2), got))
    out["1_stopping"] = dict(n=n, agree=ok, mismatches=bad[:10], passed=ok == n)
    fp = dict(
        v0=np.array([[8.0]]), tau=np.array([[1.0]]), bmax=np.array([[5.4]]), rvis=np.array([[np.inf]])
    )
    tr = static_track(0.0, 6.0, horizon=120.0)
    res2 = {}
    for model, target in (
        ("acc", C.IDM["s0"] + 6.0 * C.IDM["T"]),
        ("idm", (C.IDM["s0"] + 6.0 * C.IDM["T"]) / math.sqrt(1 - (6.0 / 8.0) ** 4)),
    ):
        o = S.simulate(tr, fp, s_init=30.0, v_init=6.0, keep_traj=1, model=model)
        t_last, xf, vf, xl = o["traj"][-1]
        gap = float(xl[0] - C.IDM["L"] - xf[0, 0])
        res2[model] = dict(gap=gap, target=target, ok=abs(gap - target) < 0.2)
    out["2_equilibrium"] = dict(res=res2, passed=all((v["ok"] for v in res2.values())))
    fp = dict(
        v0=np.array([[7.0]]), tau=np.array([[1.0]]), bmax=np.array([[5.4]]), rvis=np.array([[0.0]])
    )
    tr = static_track(0.0, 5.0, horizon=40.0)
    o = S.simulate(tr, fp, s_init=40.0, v_init=7.0)
    out["3_kinematics"] = dict(
        t_crash=float(o["t_crash"][0, 0]),
        impact=float(o["impact"][0, 0]),
        min_ttc=float(o["min_ttc"][0, 0]),
        passed=abs(o["t_crash"][0, 0] - 20.0) <= 0.1 and abs(o["impact"][0, 0] - 2.0) < 1e-06,
    )
    pop = S.population()
    b0 = {}
    for V in (10.0, 14.0, 20.0, 40.0, None):
        r = S.summarize(S.simulate(S.no_leader(), S.follower_params(pop, V, {})))
        b0["clear" if V is None else f"{V:g}"] = (r["CR"], r["CC"])
    out["4_B0"] = dict(values=b0, passed=all((v == (0.0, 0.0) for v in b0.values())))
    t = np.arange(0, 8.01, 0.1)
    v = 10.0 - 0.75 * t
    th, vh, xh, ph = S.leader_track(t, v, ext="hold")
    td, vd, xd, pd = S.leader_track(t, v, ext="decel")
    tc, vc, xc, pc = S.leader_track(t, v, ext="cut")
    i20 = int(round(20.0 / C.DT))
    i13 = int(round(13.0 / C.DT))
    i14 = int(round(13.5 / C.DT))
    out["5_extension"] = dict(
        hold_v20=float(vh[i20]),
        decel_v13=float(vd[i13]),
        decel_v13_5=float(vd[i14]),
        cut_present_9=bool(pc[int(round(9.0 / C.DT))]),
        passed=abs(vh[i20] - 4.0) < 1e-06
        and abs(vd[i13] - 0.25) < 1e-06
        and (vd[i14] == 0.0)
        and (not pc[int(round(9.0 / C.DT))]),
    )
    p1, p2 = (S.population(), S.population())
    fpa = S.follower_params(p1, 20.0, {})
    out["6_population"] = dict(
        same=all((np.array_equal(p1[k], p2[k]) for k in p1)),
        homogeneous=bool(np.all(fpa["v0"] == fpa["v0"][:, :1])),
        v0_mean=float(fpa["v0"][:, 0].mean()),
        tau_median=float(np.median(fpa["tau"])),
        bmax_mean=float(fpa["bmax"].mean()),
    )
    out["6_population"]["passed"] = out["6_population"]["same"] and out["6_population"]["homogeneous"]
    D155 = 155 * 0.3048
    vs = C.ssd_speed(D155) / 0.44704
    out["7_safe_speed"] = dict(
        mph_at_155ft=vs,
        v10=C.v_safe_human(10.0),
        v20=C.v_safe_human(20.0),
        v10_mor=C.v_safe_human(10.0, kappa=1.0),
        v20_mor=C.v_safe_human(20.0, kappa=1.0),
        passed=abs(vs - 25) < 0.6
        and abs(C.v_safe_human(10.0) - 2.97) < 0.01
        and (abs(C.v_safe_human(20.0) - 5.32) < 0.01)
        and (abs(C.v_safe_human(10.0, kappa=1.0) - 2.65) < 0.01)
        and (abs(C.v_safe_human(20.0, kappa=1.0) - 4.78) < 0.01),
    )
    import wS9_verdict as Vd

    def fake(orig20, lb_mult, orig40=0.0, gov20=0.5, b_add=0.01, other40=0.0):
        rows = []
        for V in (40.0, 20.0, 14.0, 10.0):
            for i, sc in enumerate(C.CAL_SCENES):
                o = orig20[i] if V != 40.0 else orig40
                for sd in ("A", "B"):
                    rows.append(
                        dict(
                            key="ORIG",
                            V=V,
                            scene=sc,
                            seed=sd,
                            CR=o + (b_add if sd == "B" and o > 0 else 0.0),
                            CC=1.0,
                            rho=0.5,
                        )
                    )
                    rows.append(
                        dict(
                            key="CLAMP",
                            V=V,
                            scene=sc,
                            seed=sd,
                            CR=other40 if V == 40.0 else 0.0,
                            CC=0.0,
                            rho=1.5,
                        )
                    )
                rows.append(dict(key="LB", V=V, scene=sc, seed="A", CR=lb_mult * o, CC=1.0, rho=0.4))
                if V in (20.0, 10.0):
                    rows.append(dict(key="GOV", V=V, scene=sc, seed="A", CR=gov20, CC=0.5, rho=0.95))
            rows.append(
                dict(
                    key="HUMAN", V=V, scene="-", seed="-", CR=0.0 if V == 40.0 else 0.7, CC=0.8, rho=0.6
                )
            )
            rows.append(dict(key="B0", V=V, scene="-", seed="-", CR=0.0, CC=0.0, rho=None))
        rep = []
        for sc in C.P96_SCENES:
            for k in range(16):
                rep.append(
                    dict(key="ORIG8_H", V=20.0, scene=sc, seed=f"r{k:02d}", CR=0.8 + 0.001 * k, CC=1.0)
                )
            rep.append(dict(key="GOV_H", V=20.0, scene=sc, seed="A", CR=0.2, CC=0.1))
        for r in rows + rep:
            for m in ("C1", "DV1", "DV_all", "TTCP_all", "CR_tail"):
                r.setdefault(m, 0.0)
            r.setdefault("CR_pos", [r["CR"]] * 10)
        return (rows, rep)

    ra, _ = Vd.verdict(*fake([0.9, 0.92, 0.95, 0.88, 0.91], 1.0))
    rb, _ = Vd.verdict(*fake([0.9, 0.92, 0.3, 0.88, 0.3], 2.0, orig40=0.05))
    rc, _ = Vd.verdict(*fake([0.9, 0.92, 0.95, 0.88, 0.91], 1.0, orig40=0.001, b_add=0.0, other40=0.01))
    rd, _ = Vd.verdict(*fake([0.9, 0.92, 0.95, 0.88, 0.91], 1.0, orig40=0.006, b_add=0.0))
    tw = [
        Vd.three_way_ratio(1.0, 0.9, 1.1, 0.1, 0.1),
        Vd.three_way_ratio(1.4, 1.3, 1.6, 0.14, 0.1),
        Vd.three_way_ratio(0.6, 0.5, 0.7, 0.06, 0.1),
        Vd.three_way_ratio(1.1, 0.9, 1.4, 0.11, 0.1),
        Vd.three_way_ratio(1.0, 1.0, 1.0, 0.0, 0.0),
    ]
    ca, cb = (ra["criteria"], rb["criteria"])
    out["8_verdict_logic"] = dict(
        case_a=ca,
        case_b=cb,
        gate=(ra["gate40"], rb["gate40"], rc["gate40"], rd["gate40"]),
        gate_detail=(rc["gate40_detail"], rd["gate40_detail"]),
        three_way=tw,
        passed=ca["P9-1"] == "pass"
        and ca["P9-3"] == "pass"
        and (ca["P9-2_overall"] == "pass")
        and (ca["P9-4"] == "below the reference human leader")
        and (ca["P9-5"] == "equivalent")
        and (ca["P9-6"] == "pass")
        and (ra["gate40"] is False)
        and (rb["gate40"] is True)
        and (cb["P9-3"] == "fail")
        and (cb["P9-5"] == "above")
        and (cb["P9-1"] == "partial (40 m only)")
        and (cb["P9-2"]["40"] == "no conflicts")
        and (rc["gate40"] is False)
        and (rd["gate40"] is True)
        and (ca["P9-2"]["40"] == "descriptive only (insufficient events)")
        and (tw[:3] == ["equivalent", "above", "below"])
        and tw[3].startswith("inconclusive")
        and tw[4].startswith("equivalent"),
    )
    rng = np.random.default_rng(1)
    A = {f"s{i}": {"A": 1.0 + i, "B": 2.0 + i} for i in range(5)}
    B = {f"s{i}": {"A": 0.5, "B": 0.5} for i in range(5)}
    p_, lo, hi, n = Vd.boot_diff(A, B, rng)
    p2, lo2, hi2, _ = Vd.boot_diff({f"s{i}": {"A": 3.0} for i in range(5)}, 1.0, rng)
    out["9_bootstrap"] = dict(
        point=p_,
        lo=lo,
        hi=hi,
        const=(p2, lo2, hi2),
        passed=abs(p_ - 3.0) < 1e-09 and lo < 3.0 < hi and (p2 == lo2 == hi2 == 2.0),
    )
    out["all_passed"] = all((bool(v["passed"]) for k, v in out.items() if isinstance(v, dict)))
    C.OUT.mkdir(parents=True, exist_ok=True)
    (C.OUT / "selftest.json").write_text(
        json.dumps(
            out,
            indent=1,
            ensure_ascii=False,
            default=lambda o: o.item() if hasattr(o, "item") else str(o),
        )
    )
    print(
        json.dumps(
            out,
            indent=1,
            ensure_ascii=False,
            default=lambda o: o.item() if hasattr(o, "item") else str(o),
        )
    )


if __name__ == "__main__":
    main()
