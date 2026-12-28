import math
import numpy as np
import wS9_common as C


def leader_track(t_log, v_log, horizon=C.HORIZON, dt=C.DT, ext="hold"):
    tg = np.arange(0.0, horizon + 1e-09, dt)
    t_log = np.asarray(t_log, float)
    v_log = np.asarray(v_log, float)
    v = np.interp(tg, t_log, v_log)
    te, ve = (t_log[-1], v_log[-1])
    after = tg > te + 1e-09
    present = np.ones_like(tg, bool)
    if ext == "hold":
        v[after] = ve
    elif ext == "decel":
        i4 = np.searchsorted(t_log, te - 4.0)
        acc = (ve - v_log[i4]) / (te - t_log[i4]) if te - t_log[i4] > 1.0 else 0.0
        acc = min(acc, 0.0)
        v[after] = np.maximum(0.0, ve + acc * (tg[after] - te))
    elif ext == "cut":
        v[after] = ve
        present[after] = False
    else:
        raise ValueError(ext)
    x = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)])
    return (tg, v, x, present)


def human_leader(V, v_init=C.V_CLEAR, horizon=C.HORIZON, dt=C.DT, b=C.IDM["b"], kappa=C.KAPPA_HUMAN):
    vh = C.v_safe_human(V, v_init, kappa=kappa)
    tg = np.arange(0.0, horizon + 1e-09, dt)
    v = np.maximum(vh, v_init - b * tg)
    x = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)])
    return (tg, v, x, np.ones_like(tg, bool))


def no_leader(horizon=C.HORIZON, dt=C.DT):
    tg = np.arange(0.0, horizon + 1e-09, dt)
    return (tg, np.zeros_like(tg), np.full_like(tg, 10000000.0), np.zeros_like(tg, bool))


def population(K=C.K_PLATOON, N=C.N_FOLLOW, seed=C.POP_SEED):
    rng = np.random.default_rng(seed)

    def tn(shape):
        z = rng.standard_normal(shape)
        bad = np.abs(z) > C.Z_TRUNC
        while bad.any():
            z[bad] = rng.standard_normal(bad.sum())
            bad = np.abs(z) > C.Z_TRUNC
        return z

    return dict(z_v=tn((K, N)), z_tau=rng.standard_normal((K, N)), z_b=tn((K, N)), z_r=tn((K, N)))


def follower_params(pop, V, cfg):
    zv, zt, zb, zr = (pop["z_v"], pop["z_tau"], pop["z_b"], pop["z_r"])
    if not cfg.get("hetero"):
        zv = np.repeat(zv[:, :1], zv.shape[1], axis=1)
    if V is None:
        v0 = C.V_CLEAR * (1.0 + C.SR_CLEAR * zv)
    elif cfg.get("speed") == "alt":
        v0 = C.V_CLEAR * (C.R_FOG_ALT + C.SR_FOG_ALT * zv)
    elif cfg.get("speed") == "scaled":
        r = C.r_scaled(V)
        v0 = C.V_CLEAR * r * (1.0 + C.CV_FOG * zv)
    elif cfg.get("speed") == "comply":
        vh = C.v_safe_human(V)
        v0 = vh * (1.0 + C.SR_FOG / C.R_FOG * zv)
    else:
        v0 = C.V_CLEAR * (C.R_FOG + C.SR_FOG * zv)
    tau = np.exp(C.TAU_LN_MU + C.TAU_LN_SIG * zt)
    bmax = (
        np.full_like(v0, C.BMAX_ALT) if cfg.get("bmax") == "alt" else C.G * (C.BMAX_G + C.BMAX_G_SD * zb)
    )
    if V is None:
        rv = np.full_like(v0, np.inf)
    else:
        kap = cfg.get("kappa", C.KAPPA_HUMAN)
        if kap == "spread":
            rv = (C.KAPPA_HUMAN + C.KAPPA_HUMAN_SD * zr) * C.mor(V)
        else:
            rv = np.full_like(v0, float(kap) * C.mor(V))
    return dict(v0=np.maximum(v0, 0.5), tau=tau, bmax=bmax, rvis=rv)


def a_free(v, v0, a, b, dl):
    lo = a * (1.0 - (v / v0) ** dl)
    hi = -b * (1.0 - (v0 / np.maximum(v, 1e-09)) ** (a * dl / b))
    return np.where(v <= v0, lo, hi)


def a_iidm(s, v, dv, v0, P):
    T, a, b, dl, s0 = (P["T"], P["a"], P["b"], P["delta"], P["s0"])
    sstar = s0 + np.maximum(0.0, v * T + v * dv / (2.0 * math.sqrt(a * b)))
    z = sstar / np.maximum(s, 0.001)
    af = a_free(v, v0, a, b, dl)
    afs = np.where(np.abs(af) < 1e-09, 1e-09, af)
    low = np.where(
        z >= 1.0,
        a * (1.0 - z * z),
        af * (1.0 - np.power(np.minimum(z, 1.0), np.clip(2.0 * a / afs, 0.0, 1000.0))),
    )
    high = np.where(z >= 1.0, af + a * (1.0 - z * z), af)
    return np.where(v <= v0, low, high)


def a_idm(s, v, dv, v0, P):
    T, a, b, dl, s0 = (P["T"], P["a"], P["b"], P["delta"], P["s0"])
    sstar = s0 + np.maximum(0.0, v * T + v * dv / (2.0 * math.sqrt(a * b)))
    return a_free(v, v0, a, b, dl) - a * (sstar / np.maximum(s, 0.001)) ** 2


def a_cah(s, v, vl, al, P):
    a = P["a"]
    at = np.minimum(al, a)
    sc = np.maximum(s, 0.001)
    den = vl * vl - 2.0 * sc * at
    cond = (vl * (v - vl) <= -2.0 * sc * at) & (den > 1e-06)
    b1 = v * v * at / np.where(cond, den, 1.0)
    b2 = at - (v - vl) ** 2 * (v > vl) / (2.0 * sc)
    return np.where(cond, b1, b2)


def a_acc(s, v, dv, v0, vl, al, P, c=0.99):
    ai = a_iidm(s, v, dv, v0, P)
    ac = a_cah(s, v, vl, al, P)
    b = P["b"]
    mix = (1.0 - c) * ai + c * (ac + b * np.tanh((ai - ac) / b))
    return np.where(ai >= ac, ai, mix)


def simulate(track, fp, idm=None, s_init=None, v_init=C.V_CLEAR, dt=C.DT, keep_traj=0, model="idm"):
    P = idm or C.IDM
    T, a, b, dl, s0, L = (P["T"], P["a"], P["b"], P["delta"], P["s0"], P["L"])
    if s_init is None:
        s_init = s0 + v_init * T
    tg, vL, xL, pres = track
    v0, tau, bmax, rv = (fp["v0"], fp["tau"], fp["bmax"], fp["rvis"])
    K, N = v0.shape
    idx = np.arange(1, N + 1)[None, :]
    x = np.broadcast_to(-idx * (s_init + L), (K, N)).astype(float).copy()
    v = np.full((K, N), float(v_init))
    crashed = np.zeros((K, N), bool)
    lead_crash = np.zeros(K, bool)
    lead_x_c = np.zeros(K)
    seen = np.zeros((K, N), bool)
    t_p = np.full((K, N), np.nan)
    dv_p = np.full((K, N), np.nan)
    s_p = np.full((K, N), np.nan)
    t_e = np.full((K, N), np.nan)
    vis_prev = np.zeros((K, N), bool)
    n_emerg = np.zeros((K, N), int)
    dv_emax = np.full((K, N), -np.inf)
    min_ttc = np.full((K, N), np.inf)
    max_drac = np.zeros((K, N))
    impact = np.full((K, N), np.nan)
    t_crash = np.full((K, N), np.nan)
    traj = [] if keep_traj else None
    aL = np.concatenate([np.diff(vL) / dt, [0.0]])
    prev_acc = np.zeros((K, N))

    def lead_state(k_t):
        xl = np.where(lead_crash, lead_x_c, xL[k_t])
        vl = np.where(lead_crash, 0.0, vL[k_t])
        pr = np.full(K, bool(pres[k_t])) | lead_crash
        xl = np.where(pr, xl, 10000000.0)
        return (xl, vl, pr)

    xl0, vl0, pr0 = lead_state(0)
    gap0 = np.concatenate([(xl0 - L)[:, None], x[:, :-1] - L], axis=1) - x
    init_aware = gap0 <= rv
    seen |= init_aware
    t_p[init_aware] = -np.inf
    t_e[init_aware] = -np.inf
    vis_prev = init_aware.copy()
    for k_t in range(len(tg) - 1):
        t = tg[k_t]
        xl, vl, pr = lead_state(k_t)
        xa = np.concatenate([xl[:, None], x[:, :-1]], axis=1)
        va = np.concatenate([vl[:, None], v[:, :-1]], axis=1)
        s = xa - L - x
        dv = v - va
        vis = (s <= rv) & (s < 1000000.0) & ~crashed
        emer = vis & ~vis_prev
        if emer.any():
            t_e[emer] = t
            n_emerg[emer] += 1
            dv_emax[emer] = np.maximum(dv_emax[emer], dv[emer])
            first = emer & ~seen
            seen |= first
            t_p[first] = t
            dv_p[first] = dv[first]
            s_p[first] = s[first]
        vis_prev = vis
        clo = (dv > 1e-09) & (s > 0) & ~crashed
        ttc = np.where(clo, s / np.where(clo, dv, 1.0), np.inf)
        drac = np.where(clo, dv * dv / (2.0 * np.where(clo, s, 1.0)), 0.0)
        np.minimum(min_ttc, ttc, out=min_ttc)
        np.maximum(max_drac, drac, out=max_drac)
        free = a_free(v, v0, a, b, dl)
        aware = vis & (t - t_e >= tau)
        if model == "acc":
            al = np.concatenate(
                [
                    np.where(lead_crash, 0.0, aL[k_t])[:, None],
                    np.where(crashed[:, :-1], 0.0, prev_acc[:, :-1]),
                ],
                axis=1,
            )
            acc_f = a_acc(s, v, dv, v0, va, al, P)
        else:
            acc_f = a_idm(s, v, dv, v0, P)
        acc = np.where(aware, np.maximum(acc_f, -bmax), free)
        acc = np.where(crashed, 0.0, acc)
        prev_acc = acc
        vn = v + acc * dt
        stop = vn < 0
        dx = np.where(
            stop,
            np.where(acc < 0, v * v / (-2.0 * np.where(acc < 0, acc, -1.0)), 0.0),
            0.5 * (v + np.maximum(vn, 0)) * dt,
        )
        vn = np.maximum(vn, 0.0)
        xn = x + np.where(crashed, 0.0, dx)
        vn = np.where(crashed, 0.0, vn)
        xl1, vl1, pr1 = lead_state(k_t + 1)
        xa1 = np.concatenate([xl1[:, None], xn[:, :-1]], axis=1)
        s1 = xa1 - L - xn
        hit = (s1 <= 0) & ~crashed
        if hit.any():
            for kk, ii in zip(*np.nonzero(hit)):
                va_k = vl1[kk] if ii == 0 else vn[kk, ii - 1]
                impact[kk, ii] = vn[kk, ii] - va_k
                t_crash[kk, ii] = t + dt
                crashed[kk, ii] = True
                vn[kk, ii] = 0.0
                xn[kk, ii] = xa1[kk, ii] - L
                if ii == 0:
                    lead_crash[kk] = True
                    lead_x_c[kk] = xl1[kk]
                else:
                    crashed[kk, ii - 1] = True
                    vn[kk, ii - 1] = 0.0
            min_ttc[hit] = 0.0
        x, v = (xn, vn)
        if keep_traj:
            traj.append(
                (
                    t + dt,
                    x[:keep_traj].copy(),
                    v[:keep_traj].copy(),
                    np.where(lead_crash[:keep_traj], lead_x_c[:keep_traj], xL[k_t + 1]),
                )
            )
    collided = np.isfinite(impact)
    conflict = (min_ttc < C.TTC_STAR) | (max_drac > C.DRAC_STAR) | collided
    dv_emax = np.where(np.isfinite(dv_emax), dv_emax, np.nan)
    out = dict(
        seen=seen,
        init_aware=init_aware,
        t_p=t_p,
        dv_p=dv_p,
        s_p=s_p,
        n_emerg=n_emerg,
        dv_emax=dv_emax,
        min_ttc=min_ttc,
        max_drac=max_drac,
        conflict=conflict,
        collided=collided,
        impact=impact,
        t_crash=t_crash,
        v0=v0,
    )
    if keep_traj:
        out["traj"] = traj
    return out


def _ttcp(o):
    dv, sp = (o["dv_p"], o["s_p"])
    return np.where(dv > 1e-09, sp / np.where(dv > 1e-09, dv, 1.0), 99.0)


def summarize(o):
    seen1 = o["seen"][:, 0] & ~o["init_aware"][:, 0]
    enc = o["seen"]
    res = dict(
        CR=float(o["conflict"].mean()),
        CC=float(o["collided"].sum(1).mean()),
        ES=float(o["conflict"][enc].mean()) if enc.any() else float("nan"),
        n_enc=float(enc.sum(1).mean()),
        P1=float(o["seen"][:, 0].mean()),
        P1_new=float(seen1.mean()),
        DV1=float(np.nanmean(o["dv_p"][:, 0][seen1])) if seen1.any() else float("nan"),
        DV1max=float(np.nanmean(o["dv_emax"][:, 0][seen1])) if seen1.any() else float("nan"),
        NE1=float(o["n_emerg"][:, 0].mean()),
        S1=float(np.nanmean(o["s_p"][:, 0][seen1])) if seen1.any() else float("nan"),
        TTC1_med=float(np.median(np.minimum(o["min_ttc"][:, 0], 99.0))),
        C1=float(o["conflict"][:, 0].mean()),
        X1=float(o["collided"][:, 0].mean()),
        DRAC1_med=float(np.median(o["max_drac"][:, 0])),
        impact_mean=float(np.nanmean(o["impact"])) if np.isfinite(o["impact"]).any() else float("nan"),
        DV_all=float(np.nanmean(o["dv_p"][o["seen"] & ~o["init_aware"]]))
        if (o["seen"] & ~o["init_aware"]).any()
        else float("nan"),
        MTTC_med=float(np.median(np.minimum(o["min_ttc"], 99.0))),
        TTCP1=float(np.median(_ttcp(o)[:, 0][seen1])) if seen1.any() else float("nan"),
        TTCP_all=float(np.median(_ttcp(o)[o["seen"] & ~o["init_aware"]]))
        if (o["seen"] & ~o["init_aware"]).any()
        else float("nan"),
        CR_pos=[float(x) for x in o["conflict"].mean(0)],
        CR_tail=float(o["conflict"][:, 1:].mean()),
        n_conflict=int(o["conflict"].sum()),
        n_followers=int(o["conflict"].size),
    )
    return res
