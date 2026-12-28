import json
import math
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, label, center_of_mass, binary_dilation
from scipy.signal import fftconvolve
from scipy.special import eval_legendre

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from wS4_common import (
    CER,
    OUT as P04,
    GRU_RGB,
    GRU_DEP,
    G8,
    GAMMA,
    CEXT,
    GROUPS,
    GRU_LEVELS,
    GRU_EXTRA,
    GRU_ROI,
    GRU_DCAR,
    rd01,
    rd255,
    q8,
    table,
    night_fog_recs,
    grid,
    clear_grid,
    range_map,
    face_map,
    frame_path,
    t_map,
    lin_L,
    emitter_mask_gruber,
    VEIL_SIG,
    VEIL_MOR,
)
from wR_hall import rot_hall_from_cam, CV2FLU, undistort_norm, project

OUT10 = ROOT / "outputs/p10_prep"
CALIB = json.load(open(ROOT / "data/rehearse_calib.json"))
HALL = CALIB["camera_hall"]
CAM_IN_LIDAR = CALIB["cam_in_lidar"]
CAR = CALIB["car"]
F_REH = float(HALL["f"])
F_GRU = 2355.722801
H, W = (1464, 1936)
D_CAM = json.load(open(CER / "depth" / "depth_log.json"))
SAT_REH = 250.0 / 255.0
SAT_GRU = 245.0 / 255.0
APSF_Q = 0.9
APSF_TMIN = 1.1
COS_FACING = 0.5


def ray_hall(u, v):
    x, y = undistort_norm(np.atleast_1d(np.asarray(u, float)), np.atleast_1d(np.asarray(v, float)), HALL)
    R = rot_hall_from_cam(HALL["yaw"], HALL["pitch"], HALL["roll"]) @ CV2FLU
    d = np.stack([x, y, np.ones_like(x)], -1) @ R.T
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def cam_hall():
    return np.array([0.0, 0.0, HALL["h"]])


def points_hall(twin, mask):
    rng = np.load(CER / "depth" / (twin.replace("/", "__") + ".npz"))["range"].astype(np.float64)
    vv, uu = np.nonzero(mask)
    d = ray_hall(uu.astype(float), vv.astype(float))
    return cam_hall() + rng[vv, uu][:, None] * d


def car_rear_center(twin):
    return np.array([D_CAM[twin]["car_rear_x_cam"], CAR["yc_lidar"] - CAM_IN_LIDAR[1], CAR["H"] / 2.0])


def sat_blobs(img01, thr, min_px=15):
    m = img01.mean(2) >= thr
    L, n = label(m)
    out = []
    for k in range(1, n + 1):
        mk = L == k
        s = int(mk.sum())
        if s >= min_px:
            cy, cx = center_of_mass(mk)
            out.append((s, float(cx), float(cy), mk))
    return sorted(out, key=lambda x: -x[0])


def clear_mean(T, twin):
    return np.mean([rd01(frame_path(twin, ci)) for ci in clear_grid(T, twin)], 0)


def apsf(T, q, theta, tol=1e-13, mmax=4000):
    mu = np.cos(np.asarray(theta, float))
    I = np.zeros_like(mu)
    g_prev = 0.0
    lead = None
    for m in range(0, mmax):
        g_next = math.exp(-((2 * (m + 1) + 1) / (m + 1)) * (1 - q**m) * T - (m + 2) * math.log(T))
        c = g_prev + g_next
        if lead is None and c > 0:
            lead = c
        if lead is not None and c < tol * lead and (m > 5):
            break
        I += c * eval_legendre(m, mu)
        g_prev = g_next
    return I


_APN = {}


def apsf_profile_norm(T, f, R, q=APSF_Q):
    key = (round(float(T), 9), float(f), int(R), q)
    if key not in _APN:
        Te = max(float(T), APSF_TMIN)
        r = np.arange(0, int(R) + 3, 0.5)
        th = np.arctan(r / f)
        prof = apsf(Te, q, th) * np.cos(th) ** 3
        m = r <= R
        tot = float(np.trapezoid(prof[m] * 2 * np.pi * r[m], r[m]))
        _APN[key] = (r, prof, tot, {"T": float(T), "T_used": Te, "q": q, "R_px": int(R)})
    return _APN[key]


def apsf_point_glow(S, comps, Ts, f, R, zero=False):
    Hh, Ww = S.shape[:2]
    G = np.zeros((Hh, Ww, S.shape[2]))
    yy, xx = np.mgrid[0:Hh, 0:Ww]
    for mk, T in zip(comps, Ts):
        E = S[mk].sum(0)
        if not mk.any() or not np.any(E):
            continue
        cy, cx = center_of_mass(mk)
        r, prof, tot, _ = apsf_profile_norm(T, f, R)
        K = np.zeros((Hh, Ww)) if zero else np.interp(np.hypot(xx - cx, yy - cy), r, prof) / tot
        G += K[:, :, None] * E[None, None, :]
    return G


def apsf_kernel2d(T, f, R, q=APSF_Q):
    Te = max(float(T), APSF_TMIN)
    r = np.arange(0, int(math.ceil(R * math.sqrt(2))) + 2, 0.5)
    prof = apsf(Te, q, np.arctan(r / f)) * np.cos(np.arctan(r / f)) ** 3
    return (kernel_from_profile(r, prof, R), {"T": float(T), "T_used": Te, "q": q})


def kernel_from_profile(r, prof, R, normalize=True):
    n = int(R)
    yy, xx = np.mgrid[-n : n + 1, -n : n + 1]
    rr = np.hypot(xx, yy)
    K = np.interp(rr, r, np.clip(prof, 0, None), right=0.0)
    K[rr > R] = 0.0
    s = K.sum()
    return (K / s if s > 0 else K) if normalize else K


def radial_profile(img, cx, cy, edges, use=None):
    Hh, Ww = img.shape
    yy, xx = np.mgrid[0:Hh, 0:Ww]
    rr = np.hypot(xx - cx, yy - cy)
    ok = np.ones_like(rr, bool) if use is None else use
    idx = np.digitize(rr, edges) - 1
    mean, cnt = ([], [])
    for j in range(len(edges) - 1):
        m = ok & (idx == j)
        cnt.append(int(m.sum()))
        mean.append(float(img[m].mean()) if m.any() else float("nan"))
    return (0.5 * (np.asarray(edges[:-1]) + np.asarray(edges[1:])), np.asarray(mean), np.asarray(cnt))


TAPER = 0.75


def excess_kernel(rc, ex, sat_ring, base_lo, base_hi, R):
    b = float(np.nanmean(ex[(rc >= base_lo) & (rc < base_hi)]))
    e = np.clip(ex - b, 0, None)
    j0 = int(np.argmax(~sat_ring)) if (~sat_ring).any() else len(rc) - 1
    e[:j0] = e[j0]
    e[rc > R] = 0.0
    e = np.nan_to_num(e)
    w = np.where(
        rc <= TAPER * R,
        1.0,
        0.5 * (1 + np.cos(np.pi * np.clip((rc - TAPER * R) / ((1 - TAPER) * R), 0, 1))),
    )
    e = e * w
    rr, pp = (np.concatenate([[0.0], rc]), np.concatenate([[e[0]], e]))
    K = kernel_from_profile(rr, pp, R)
    energy = float(kernel_from_profile(rr, pp, R, normalize=False).sum())
    return (
        K,
        {
            "baseline": b,
            "r_sat": float(rc[j0]),
            "energy": energy,
            "profile_r": rc.tolist(),
            "profile_excess_minus_base": e.tolist(),
        },
    )


def energy_within(K, radii):
    n = K.shape[0] // 2
    yy, xx = np.mgrid[-n : n + 1, -n : n + 1]
    rr = np.hypot(xx, yy)
    return {int(r): float(K[rr <= r].sum()) for r in radii}


def glow(S, K):
    return np.clip(
        np.stack([fftconvolve(S[..., c], K, mode="same") for c in range(S.shape[2])], -1), 0, None
    )


def render_reh(J, t, A_lin, t_ill, gain, G):
    return np.clip(J**GAMMA * t * t_ill * gain + G + A_lin * (1 - t), 0, 1) ** (1 / GAMMA)


def veil_field_reh_gen(group, T, term_fn, rows=128):
    recs = [k for k in night_fog_recs(T) if T[k]["light_group"] == group and T[k]["mor"] == VEIL_MOR]
    assert len(recs) == 3, recs
    I8, J8, TT, TI, GN, GG = ([], [], [], [], [], [])
    for rec in recs:
        r = T[rec]
        tw = r["twin"]
        t10 = t_map(range_map(tw), VEIL_MOR).astype(np.float32)
        for k, i, ci in grid(T, rec):
            I8.append(np.asarray(Image.open(frame_path(rec, i)).convert("RGB")))
            J8.append(np.asarray(Image.open(frame_path(tw, ci)).convert("RGB")))
            TT.append(t10)
            ti, gn, gg = term_fn(rec, tw, k)
            TI.append(ti)
            GN.append(gn)
            GG.append(gg)
    med = np.zeros((H, W, 3), np.float32)
    for y0 in range(0, H, rows):
        y1 = min(y0 + rows, H)
        st = []
        for I, J, t, ti, gn, gg in zip(I8, J8, TT, TI, GN, GG):
            Il = (I[y0:y1].astype(np.float64) / 255) ** GAMMA
            Jl = (J[y0:y1].astype(np.float64) / 255) ** GAMMA
            tt = t[y0:y1, :, None].astype(np.float64)
            tti = ti[y0:y1] if isinstance(ti, np.ndarray) else ti
            gni = gn[y0:y1] if isinstance(gn, np.ndarray) else gn
            ggi = gg[y0:y1] if isinstance(gg, np.ndarray) else gg
            st.append(((Il - Jl * tt * tti * gni - ggi) / (1 - tt)).astype(np.float32))
        med[y0:y1] = np.median(np.stack(st), axis=0)
    return np.clip(
        gaussian_filter(np.clip(med, 0, 1).astype(np.float64), (VEIL_SIG, VEIL_SIG, 0)), 0, 1
    ).astype(np.float32)


def gru_source_mask(sc, dn):
    M = np.mean([rd01(GRU_RGB / f"scene{sc}_{dn}_clear_{k}.png") for k in range(10)], 0)
    sat = (M >= SAT_GRU).any(2)
    return emitter_mask_gruber(sc, dn) | sat if dn == "night" else sat


def gru_glow_field(Jmean, t, src, K):
    return glow(Jmean**GAMMA * (1 - t)[:, :, None] * src[:, :, None], K)


TL_CLIP = 0.9
TL_V = 30
TL_SAT = 0.95
CAR_SCENES = (2, 3, 4)


def gru_clipped_emitters(sc):
    M = np.mean([rd01(GRU_RGB / f"scene{sc}_night_clear_{k}.png") for k in range(10)], 0)
    return emitter_mask_gruber(sc, "night") & (M.max(2) >= TL_CLIP)


def tail_gain_terms(sc, airlight):
    d = np.load(GRU_DEP / f"scene{sc}.npz")["arr_0"].astype(np.float64)
    A = airlight(sc, "night", d)
    t = np.exp(-2.996 * d / TL_V)[:, :, None]
    F = np.mean([rd01(GRU_RGB / f"scene{sc}_night_fog{TL_V}_{k}.png") for k in range(10)], 0)
    J = np.mean([rd01(GRU_RGB / f"scene{sc}_night_clear_{k}.png") for k in range(10)], 0)
    cm = gru_clipped_emitters(sc)
    use = cm & ~(F >= TL_SAT).any(2)
    num = (F**GAMMA - A**GAMMA * (1 - t))[use].sum(0)
    den = (J**GAMMA * t)[use].sum(0)
    return (
        num,
        den,
        {
            "n_clipped": int(cm.sum()),
            "n_used": int(use.sum()),
            "own_gain_diagnostic": (num / den).tolist(),
        },
    )


def tail_gain_loso(h, airlight):
    terms = {s: tail_gain_terms(s, airlight) for s in CAR_SCENES if s != h}
    num = sum((v[0] for v in terms.values()))
    den = sum((v[1] for v in terms.values()))
    return (
        num / den,
        {
            "held_out": h,
            "from_scenes": sorted(terms),
            "V": TL_V,
            "per_scene": {s: v[2] for s, v in terms.items()},
        },
    )


def render_gru_gain(J, t, A, Gm):
    t3 = t[:, :, None]
    return q8(np.clip(J**GAMMA * Gm * t3 + A**GAMMA * (1 - t3), 0, 1) ** (1 / GAMMA))




def prereg_gate(marker, ledger=None):
    if marker != "P0-10":
        raise SystemExit("Select this protocol with --prereg P0-10")
    return marker


def render_gru_glow(J, t, A, Gf):
    return q8(np.clip(lin_L(J, t[:, :, None], A) + Gf, 0, 1) ** (1 / GAMMA))
