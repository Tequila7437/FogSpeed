import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wS9_common as C
import wS9_sim as S
import wS9_run as R
import wS9b_run as B9
import wS9c_run as C9

ARMS_D = ("orig", "capclamp49", "g8", "g8ns")
T_MED, T_SIG_LN = (2.13, 0.676)
POP_SEED_T = 20261219
T_WARM = 100.0
CONFIGS_D = {
    "d_main": {"kappa": "spread", "init": "equil", "warm": True},
    "d_nowarm": {"kappa": "spread", "init": "equil", "warm": False},
    "d_fixedT": {"kappa": "spread", "init": "equil", "warm": True, "Tfix": C.IDM["T"]},
    "d_oldinit": {},
    "d_A": {"init": "equil", "Tfix": C.IDM["T"]},
    "d_AB": {"init": "equil"},
    "d_C": {"kappa": "spread"},
}
TTC_MAIN, DRAC_MAIN = (1.5, 3.4)


def sample_T(K, N, seed=POP_SEED_T):
    z = np.random.default_rng(seed).standard_normal((K, N))
    return T_MED * np.exp(T_SIG_LN * z)


def simulate(
    track,
    fp,
    idm=None,
    s_init=None,
    v_init=C.V_CLEAR,
    dt=C.DT,
    keep_traj=0,
    model="idm",
    x_init=None,
    probe_every=0,
    record_first=False,
):
    P = idm or C.IDM
    T, a, b, dl, s0, L = (P["T"], P["a"], P["b"], P["delta"], P["s0"], P["L"])
    tg, vL, xL, pres = track
    v0, tau, bmax, rv = (fp["v0"], fp["tau"], fp["bmax"], fp["rvis"])
    K, N = v0.shape
    idx = np.arange(1, N + 1)[None, :]
    if x_init is not None:
        x = np.asarray(x_init, float).copy()
    else:
        if s_init is None:
            s_init = s0 + v_init * T
        if np.ndim(s_init) == 0:
            x = np.broadcast_to(-idx * (s_init + L), (K, N)).astype(float).copy()
        else:
            x = -np.cumsum(np.asarray(s_init, float) + L, axis=1)
    v = (
        np.full((K, N), float(v_init))
        if np.ndim(v_init) == 0
        else np.broadcast_to(np.asarray(v_init, float), (K, N)).astype(float).copy()
    )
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
    if record_first:
        first_tick = np.full(K, -1, dtype=np.int32)
    probe = [] if probe_every else None
    pstep = int(round(probe_every / dt)) if probe_every else 0
    if np.ndim(vL) == 1:
        aL = np.concatenate([np.diff(vL) / dt, [0.0]])
    else:
        aL = np.concatenate([np.diff(vL, axis=0) / dt, np.zeros((1, np.shape(vL)[1]))], axis=0)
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
        if pstep and k_t % pstep == 0:
            probe.append((float(t), s[:, -1].copy(), v[:, -1].copy(), vis[:, -1].copy()))
        clo = (dv > 1e-09) & (s > 0) & ~crashed
        ttc = np.where(clo, s / np.where(clo, dv, 1.0), np.inf)
        drac = np.where(clo, dv * dv / (2.0 * np.where(clo, s, 1.0)), 0.0)
        np.minimum(min_ttc, ttc, out=min_ttc)
        np.maximum(max_drac, drac, out=max_drac)
        free = S.a_free(v, v0, a, b, dl)
        aware = vis & (t - t_e >= tau)
        if model == "acc":
            al = np.concatenate(
                [
                    np.where(lead_crash, 0.0, aL[k_t])[:, None],
                    np.where(crashed[:, :-1], 0.0, prev_acc[:, :-1]),
                ],
                axis=1,
            )
            acc_f = S.a_acc(s, v, dv, v0, va, al, P)
        else:
            acc_f = S.a_idm(s, v, dv, v0, P)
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
        if record_first:
            crossed = (ttc[:, 0] < C.TTC_STAR) | (drac[:, 0] > C.DRAC_STAR)
            first_tick[(first_tick < 0) & crossed] = k_t
            first_tick[(first_tick < 0) & hit[:, 0]] = k_t + 1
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
    if record_first:
        assert np.array_equal(first_tick >= 0, conflict[:, 0])
        out["first_tick"] = first_tick
    if keep_traj:
        out["traj"] = traj
    out["_state"] = dict(x=x, v=v, crashed=crashed, lead_crash=lead_crash, probe=probe)
    return out


def trunc_track(track, t_cut):
    n = int(np.searchsorted(np.asarray(track[0]), t_cut + 1e-09, side="right"))
    return tuple((np.asarray(a)[:n] for a in track))


def warm_track(v_plat, t_warm=T_WARM, dt=C.DT):
    tg = np.arange(0.0, t_warm + 1e-09, dt)
    vL = np.broadcast_to(np.asarray(v_plat, float)[None, :], (len(tg), len(v_plat))).copy()
    xL = np.asarray(v_plat, float)[None, :] * tg[:, None]
    return (tg, vL, xL, np.ones_like(tg, bool))


def warmup(fp, P, s_arr, v_arr, t_warm=T_WARM, model="idm", probe_every=0):
    v_plat = fp["v0"][:, 0]
    tr = warm_track(v_plat, t_warm)
    o = simulate(tr, fp, idm=P, s_init=s_arr, v_init=v_arr, model=model, probe_every=probe_every)
    st = o["_state"]
    x = st["x"] - tr[2][-1][:, None]
    diag = dict(
        n_warm_crash=int(st["crashed"].sum()),
        n_warm_lead_crash=int(st["lead_crash"].sum()),
        probe=st["probe"],
        t_warm_run=float(tr[0][-1]),
        g1_pre=tr[2][-1] - P["L"] - st["x"][:, 0],
    )
    return (x, st["v"], diag)


def init_state_mismatch(init_aware, x_start, track, rv, L):
    K = x_start.shape[0]
    xl0 = float(track[2][0]) if bool(track[3][0]) else 10000000.0
    gap = np.concatenate([np.full((K, 1), xl0 - L), x_start[:, :-1] - L], axis=1) - x_start
    return int((np.asarray(init_aware) != (gap <= rv)).sum())


def run_one_d(meta, track, V, pop, cfg, v_init=None, probe_every=0, _st=None):
    idm = dict(C.IDM_CITY if cfg.get("idm") == "city" else C.IDM)
    fp = S.follower_params(pop, V, cfg)
    K, N = fp["v0"].shape
    extra = {}
    if cfg.get("init") == "equil":
        Tv = np.full((K, N), float(cfg["Tfix"])) if cfg.get("Tfix") else pop["T"][:K, :N]
        idm["T"] = Tv
        s_arr = idm["s0"] + fp["v0"] * Tv
        if _st is not None:
            if "T_idm" in _st:
                idm["T"] = _st["T_idm"]
            if "s_arr" in _st:
                s_arr = np.broadcast_to(np.asarray(_st["s_arr"], float), (K, N)).astype(float).copy()
        v_arr = fp["v0"].copy()
        T_in = np.broadcast_to(np.asarray(idm["T"], float), (K, N))
        extra.update(
            T_med_samp=float(np.median(Tv)),
            T_sdln_idm=float(np.std(np.log(T_in))),
            s_eq_med=float(np.median(s_arr)),
            s_eq_p15=float(np.percentile(s_arr, 15)),
            s_eq_p85=float(np.percentile(s_arr, 85)),
        )
        if cfg.get("warm"):
            x0, v0a, diag = warmup(
                fp, idm, s_arr, v_arr, model=cfg.get("model", "idm"), probe_every=probe_every
            )
            extra.update(
                n_warm_crash=diag["n_warm_crash"],
                n_warm_lead_crash=diag["n_warm_lead_crash"],
                t_warm=diag["t_warm_run"],
            )
            o = simulate(track, fp, idm=idm, x_init=x0, v_init=v0a, model=cfg.get("model", "idm"))
            gap_sw = np.concatenate([np.full((K, 1), -idm["L"]), x0[:, :-1] - idm["L"]], axis=1) - x0
            extra.update(g1_shift_err=float(np.max(np.abs(gap_sw[:, 0] - diag["g1_pre"]))))
            x_start = x0
        else:
            extra.update(n_warm_crash=0, n_warm_lead_crash=0, t_warm=0.0, g1_shift_err=None)
            o = simulate(track, fp, idm=idm, s_init=s_arr, v_init=v_arr, model=cfg.get("model", "idm"))
            gap_sw = s_arr
            x_start = -np.cumsum(s_arr + idm["L"], axis=1)
        n_mis = init_state_mismatch(o["init_aware"], x_start, track, fp["rvis"], idm["L"])
        assert n_mis == 0, (
            meta.get("name"),
            "Initial visibility does not match the follower positions",
            n_mis,
        )
        v_init_rep = float(np.median(v_arr))
    else:
        v_init = float(track[1][0]) if v_init is None else float(v_init)
        s_init = (idm["s0"] + v_init * idm["T"]) * cfg.get("loose", 1.0)
        o = simulate(track, fp, idm=idm, s_init=s_init, v_init=v_init, model=cfg.get("model", "idm"))
        gap_sw = np.full((K, N), float(s_init))
        v_init_rep = v_init
    res = S.summarize(o)
    rv = fp["rvis"]
    d_sw = gap_sw - rv
    fin = np.isfinite(d_sw)
    extra.update(
        s_sw_med=float(np.median(gap_sw)),
        s_sw_p15=float(np.percentile(gap_sw, 15)),
        s_sw_p85=float(np.percentile(gap_sw, 85)),
        rvis_med=float(np.median(rv)) if np.isfinite(rv).all() else None,
        rvis_sd_rel=float(np.std(rv) / C.mor(V)) if V is not None and np.isfinite(rv).all() else None,
        d_sw_med=float(np.median(d_sw[fin])) if fin.any() else None,
        vis0_all=float(o["init_aware"].mean()),
        vis0_first=float(o["init_aware"][:, 0].mean()),
        K_plat=K,
        N_follow=N,
    )
    v48 = R.mean_speed(track[0], track[1] if np.ndim(track[1]) == 1 else track[1][:, 0])
    venv = C.V_ENV_G3.get(V)
    res.update(v48=v48, rho=v48 / venv if venv else None, v_init=v_init_rep, **extra)
    return {**meta, **res}


def make_pop(K=C.K_PLATOON, N=C.N_FOLLOW):
    pop = S.population(K=C.K_PLATOON, N=N)
    pop["T"] = sample_T(C.K_PLATOON, N)
    return {k: v[:K] for k, v in pop.items()}


def leader_runs(arms=ARMS_D, fogs=None, scenes=None):
    runs, problems = C9.leader_runs(arms=list(arms))
    out = []
    for meta, t, v in runs:
        if fogs and meta["fog"] not in fogs:
            continue
        if scenes and meta["scene"] not in scenes:
            continue
        out.append((meta, t, v))
    return (out, problems)
