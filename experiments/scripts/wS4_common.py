import json
import math
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from wR_r3_select import pick
from wR_loop_prep import fid_of

CER = Path(str(_ROOT / "data/roadview/cerema_car"))
W2 = ROOT / "outputs/w2"
OUT = ROOT / "outputs/p04_prep"
GRU = Path(str(_ROOT / "data/PixelAccurateBenchmark/data"))
GRU_RGB = GRU / "rgb_left_8bit/rgb_left_8bit"
GRU_DEP = GRU / "intermetric_rgb_left/intermetric_rgb_left"
G8 = Path(str(_ROOT / "data/chamber_g8"))
GAMMA = 2.2
CEXT = 2.996
NGRID = 10
SRC_W, SRC_H, CROP_H, OUT_W, OUT_H = (1936, 1464, 1089, 1600, 900)
GROUPS = ("night_lights_on", "night_lights_off")
SIGC = 3.0
BAND = (2.0, 16.0)
F2_AMP = 2.0
SEED_P04 = 4407
GRU_LEVELS = list(range(20, 101, 5))
GRU_EXTRA = [8, 10, 12, 14, 16, 18]
GRU_SCENES = (1, 2, 3, 4)
GRU_DN = ("day", "night")
GRU_ROI = {3: (460, 715, 560, 885), 4: (470, 690, 860, 1110)}
GRU_DCAR = {2: 16.0, 3: 13.0, 4: 21.5}


def rd01(p):
    return np.asarray(Image.open(p).convert("RGB"), np.float64) / 255


def rd255(p):
    return np.asarray(Image.open(p).convert("RGB"), np.float64)


def q8(E):
    return (E * 255 + 0.5).astype(np.uint8)


def band(x):
    return gaussian_filter(x, (BAND[0], BAND[0], 0)) - gaussian_filter(x, (BAND[1], BAND[1], 0))


def median_u8(hist):
    n = int(hist.sum())
    c = np.cumsum(hist)
    lo = int(np.searchsorted(c, (n - 1) // 2 + 1))
    hi = int(np.searchsorted(c, n // 2 + 1))
    return (lo + hi) / 2.0


def table():
    return {r["rec"]: r for r in json.load(open(CER / "table.json"))["recordings"]}


def night_fog_recs(T=None):
    T = T or table()
    return sorted(
        (
            k
            for k, r in T.items()
            if r["weather"] == "fog" and r.get("twin") and (r["light_group"] in GROUPS)
        )
    )


def grid(T, rec):
    r = T[rec]
    fi = pick(r["n_rgb"], NGRID)
    ci = pick(T[r["twin"]]["n_rgb"], NGRID)
    return [(k, i, ci[k % len(ci)]) for k, i in enumerate(fi)]


def clear_grid(T, twin):
    return pick(T[twin]["n_rgb"], NGRID)


def range_map(twin):
    rng = np.load(CER / "depth" / (twin.replace("/", "__") + ".npz"))["range"].astype(np.float64)
    return np.where(np.isfinite(rng), rng, 1000.0)


def face_map(twin):
    return np.load(CER / "depth" / (twin.replace("/", "__") + ".npz"))["face"]


def frame_path(rec, i):
    return CER / "frames" / rec / "rgb" / f"{i:05d}.jpg"


def t_map(rng, mor):
    return np.exp(-(CEXT / mor) * rng)


def airlight_rehearse(group, T=None, far=20.0):
    T = T or table()
    recs = [k for k in night_fog_recs(T) if T[k]["light_group"] == group and T[k]["mor"] == 10.0]
    assert len(recs) == 3, recs
    H = np.zeros((3, 256), np.int64)
    npx = 0
    for rec in recs:
        m = range_map(T[rec]["twin"]) >= far
        for _, i, _ in grid(T, rec):
            x = np.asarray(Image.open(frame_path(rec, i)).convert("RGB"))[m]
            npx += len(x)
            for c in range(3):
                H[c] += np.bincount(x[:, c], minlength=256)
    A = np.array([median_u8(H[c]) for c in range(3)]) / 255.0
    return (A, {"recs": recs, "n_px": int(npx), "far_m": far})


def render_S(J, t, A):
    return np.clip(J * t + A * (1 - t), 0, 1)


def render_L(J, t, A):
    return np.clip(J**GAMMA * t + np.clip(A, 0, None) ** GAMMA * (1 - t), 0, 1) ** (1 / GAMMA)


def render_N1(J, t, A, g):
    return np.clip(g * J**GAMMA * t + np.clip(A, 0, None) ** GAMMA * (1 - t), 0, 1) ** (1 / GAMMA)


def lin_L(J, t, A):
    return J**GAMMA * t + A**GAMMA * (1 - t)


def render_Lg(J, t, A, F):
    L = lin_L(J, t, A)
    g = float((F**GAMMA).mean() / L.mean())
    return (np.clip(g * L, 0, 1) ** (1 / GAMMA), g)


def to_court(img):
    assert img.size == (SRC_W, SRC_H), img.size
    return img.crop((0, 0, SRC_W, CROP_H)).resize((OUT_W, OUT_H), Image.LANCZOS)


def court_map(a, resample=Image.BILINEAR):
    im = (
        Image.fromarray(a.astype(np.float32), mode="F")
        if resample != Image.NEAREST
        else Image.fromarray(a.astype(np.int32), mode="I")
    )
    return np.asarray(im.crop((0, 0, SRC_W, CROP_H)).resize((OUT_W, OUT_H), resample), np.float64)


_CB = {}


def c_band():
    if "c" not in _CB:
        f = gaussian_filter(np.random.default_rng(2891).standard_normal((1200, 1600)), SIGC)
        b = (gaussian_filter(f, 2.0) - gaussian_filter(f, 16.0))[100:-100, 100:-100]
        _CB["c"] = float(b.std())
        _CB["pix"] = float(f.std())
    return _CB["c"]


def unit_field(seed, shape):
    return gaussian_filter(np.random.default_rng(seed).standard_normal(shape), SIGC) / c_band()


def add_field(X255, F, amp):
    return np.clip(np.rint(X255 + amp * F[:, :, None]), 0, 255).astype(np.uint8)


def roi_crop(x, box, pad=60):
    y0, y1, x0, x1 = box
    H, Wd = x.shape[:2]
    return x[max(y0 - pad, 0) : min(y1 + pad, H), max(x0 - pad, 0) : min(x1 + pad, Wd)]


def box_of(mask, pad=60):
    ys, xs = np.where(mask)
    return (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)


def perp_fluct(Ha, Hb, mk, jb):
    d = Ha - Hb
    d = d - d[mk].mean(axis=0)
    full = float(d[mk].std() / math.sqrt(2))
    beta = float((d * jb)[mk].sum() / (jb * jb)[mk].sum())
    return (full, float((d - beta * jb)[mk].std() / math.sqrt(2)))


def amp_along(H, mk, jb):
    h = H - H[mk].mean(axis=0)
    return float((h * jb)[mk].mean() / jb[mk].std())


VEIL_SIG = 32.0
VEIL_MOR = 10.0


def render_LA(J, t, A_lin):
    return np.clip(J**GAMMA * t + A_lin * (1 - t), 0, 1) ** (1 / GAMMA)


def veil_field_rehearse(group, T=None, rows=128):
    T = T or table()
    recs = [k for k in night_fog_recs(T) if T[k]["light_group"] == group and T[k]["mor"] == VEIL_MOR]
    assert len(recs) == 3, recs
    I8, J8, TT = ([], [], [])
    for rec in recs:
        r = T[rec]
        tw = r["twin"]
        t10 = t_map(range_map(tw), VEIL_MOR).astype(np.float32)
        for _, i, ci in grid(T, rec):
            I8.append(np.asarray(Image.open(frame_path(rec, i)).convert("RGB")))
            J8.append(np.asarray(Image.open(frame_path(tw, ci)).convert("RGB")))
            TT.append(t10)
    H, Wd = I8[0].shape[:2]
    med = np.zeros((H, Wd, 3), np.float32)
    for y0 in range(0, H, rows):
        y1 = min(y0 + rows, H)
        st = []
        for I, J, t in zip(I8, J8, TT):
            Il = (I[y0:y1].astype(np.float64) / 255) ** GAMMA
            Jl = (J[y0:y1].astype(np.float64) / 255) ** GAMMA
            tt = t[y0:y1, :, None].astype(np.float64)
            st.append(((Il - Jl * tt) / (1 - tt)).astype(np.float32))
        med[y0:y1] = np.median(np.stack(st), axis=0)
    A_lin = np.clip(
        gaussian_filter(np.clip(med, 0, 1).astype(np.float64), (VEIL_SIG, VEIL_SIG, 0)), 0, 1
    ).astype(np.float32)
    return (A_lin, {"recs": recs, "n_frames": len(I8), "sigma_px": VEIL_SIG, "mor": VEIL_MOR})


def veil_gruber(J, F, d, V, g=1.0):
    t = np.exp(-2.996 * d / V)[:, :, None]
    S = g * J**GAMMA * t
    B = np.clip(
        gaussian_filter(F**GAMMA, (VEIL_SIG, VEIL_SIG, 0)) - gaussian_filter(S, (VEIL_SIG, VEIL_SIG, 0)),
        0,
        None,
    )
    return (S, B)


def render_L2(J, t, A_lin, t_ill):
    return np.clip(J**GAMMA * t * t_ill + A_lin * (1 - t), 0, 1) ** (1 / GAMMA)


def veil_field_rehearse2(group, T=None, two_way=True, rows=128):
    T = T or table()
    recs = [k for k in night_fog_recs(T) if T[k]["light_group"] == group and T[k]["mor"] == VEIL_MOR]
    assert len(recs) == 3, recs
    I8, J8, TT = ([], [], [])
    for rec in recs:
        r = T[rec]
        tw = r["twin"]
        t10 = t_map(range_map(tw), VEIL_MOR).astype(np.float32)
        for _, i, ci in grid(T, rec):
            I8.append(np.asarray(Image.open(frame_path(rec, i)).convert("RGB")))
            J8.append(np.asarray(Image.open(frame_path(tw, ci)).convert("RGB")))
            TT.append(t10)
    H, Wd = I8[0].shape[:2]
    med = np.zeros((H, Wd, 3), np.float32)
    for y0 in range(0, H, rows):
        y1 = min(y0 + rows, H)
        st = []
        for I, J, t in zip(I8, J8, TT):
            Il = (I[y0:y1].astype(np.float64) / 255) ** GAMMA
            Jl = (J[y0:y1].astype(np.float64) / 255) ** GAMMA
            tt = t[y0:y1, :, None].astype(np.float64)
            tti = tt if two_way else 1.0
            st.append(((Il - Jl * tt * tti) / (1 - tt)).astype(np.float32))
        med[y0:y1] = np.median(np.stack(st), axis=0)
    return np.clip(
        gaussian_filter(np.clip(med, 0, 1).astype(np.float64), (VEIL_SIG, VEIL_SIG, 0)), 0, 1
    ).astype(np.float32)


def emitter_mask_gruber(sc, dn="night"):
    from scipy.ndimage import binary_dilation

    M = np.mean([rd01(GRU_RGB / f"scene{sc}_{dn}_clear_{k}.png") for k in range(10)], 0)
    R, G_, B_ = (M[..., 0], M[..., 1], M[..., 2])
    return binary_dilation((R >= 0.55) & (R >= 1.8 * G_) & (R >= 1.8 * B_), iterations=3)


def veil_gruber2(J, F, d, V, t_ill):
    t = np.exp(-2.996 * d / V)[:, :, None]
    S = 1.0 * J**GAMMA * t * t_ill
    B = np.clip(
        gaussian_filter(F**GAMMA, (VEIL_SIG, VEIL_SIG, 0)) - gaussian_filter(S, (VEIL_SIG, VEIL_SIG, 0)),
        0,
        None,
    )
    return (S, B)
