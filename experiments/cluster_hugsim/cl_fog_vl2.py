import argparse
import dataclasses
import json
import os
import pickle
import subprocess
import sys
import threading
import time
import traceback

sys.path.append(os.getcwd())
import numpy as np


def io_with_watchdog(fn, proc, timeout):
    box = {}

    def run():
        try:
            box["v"] = fn()
        except Exception as e:
            box["e"] = e

    th = threading.Thread(target=run, daemon=True)
    th.start()
    t0 = time.time()
    while th.is_alive():
        th.join(0.5)
        if not th.is_alive():
            break
        if proc.poll() is not None:
            raise RuntimeError(f"Driving client exited with code {proc.returncode}")
        if time.time() - t0 > timeout:
            raise RuntimeError(f"Pipe timed out after {timeout} s")
    if "e" in box:
        raise box["e"]
    return box.get("v")


def lead_amp(clear_rgb, fog_rgb, depth, info, V=None, rect_down=0.3, sig_ref=8.0, pad_ref=24):
    from scipy.ndimage import gaussian_filter
    import box_proj

    if not info["obj_boxes"]:
        return None
    ob = info["obj_boxes"][0]
    p = box_proj.project_box(info["ego_box"], ob, box_proj.cam_from_info(info, rect_down))
    if p is None:
        return None
    H, W = depth.shape
    x1, y1, x2, y2 = (
        int(max(0, np.floor(p[0]))),
        int(max(0, np.floor(p[1]))),
        int(min(W, np.ceil(p[2]))),
        int(min(H, np.ceil(p[3]))),
    )
    out = {
        "a": None,
        "aJ": None,
        "box": [x1, y1, x2, y2],
        "z_near": float(p[4]),
        "d_lead": None,
        "t_lead": None,
    }
    if x2 - x1 < 4 or y2 - y1 < 4:
        return out
    d = depth[y1:y2, x1:x2].astype(np.float64)
    sel = (d > p[4] - 2.0) & (d < p[4] + float(ob[4]) + 2.0)
    if sel.sum() >= 9:
        out["d_lead"] = float(np.median(d[sel]))
        if V:
            out["t_lead"] = float(np.median(np.exp(-(3.912 / V) * d[sel])))
    sc = W / 1600.0
    sig, pad = (sig_ref * sc, int(round(pad_ref * sc)))
    ya, yb, xa, xb = (max(0, y1 - pad), min(H, y2 + pad), max(0, x1 - pad), min(W, x2 + pad))
    if yb - ya <= 2 * pad + 4 or xb - xa <= 2 * pad + 4:
        return out
    J = clear_rgb[ya:yb, xa:xb].astype(np.float64) / 255
    X = fog_rgb[ya:yb, xa:xb].astype(np.float64) / 255
    hj = J - gaussian_filter(J, (sig, sig, 0))
    hx = X - gaussian_filter(X, (sig, sig, 0))
    hj = hj[pad:-pad, pad:-pad]
    hx = hx[pad:-pad, pad:-pad]
    hj = hj - hj.mean((0, 1))
    hx = hx - hx.mean((0, 1))
    vj = float((hj * hj).mean())
    cov = float((hx * hj).mean())
    out["a"] = max(0.0, cov) / np.sqrt(max(vj, 1e-12)) * 255
    out["aJ"] = float(np.sqrt(vj) * 255)
    return out


def marks(img, road):
    import cv2

    g = img.mean(2).astype(np.float32)
    sat = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 1] / 255.0
    d = g - cv2.medianBlur(g.astype(np.uint8), 45).astype(np.float32)
    if road.sum() < 500:
        return np.zeros_like(road)
    tau = max(9.0, float(np.percentile(d[road], 99)) * 0.3)
    m = road & (d > tau) & (sat < 0.15)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 20:
            keep |= lab == i
    return (cv2.dilate(keep.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & road


def smooth_fill(img, m, sig=12.0):
    import cv2

    if not m.any():
        return img
    w = (~m).astype(np.float32)
    f = img.astype(np.float32)
    num = cv2.GaussianBlur(f * w[..., None], (0, 0), sig)
    den = cv2.GaussianBlur(w, (0, 0), sig)[..., None]
    out = f.copy()
    out[m] = (num / np.maximum(den, 0.001))[m]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


OFFS = (
    [(0, s * dx) for dx in (40, 80, 120) for s in (1, -1)]
    + [(s * dy, 0) for dy in (20, 40) for s in (1, -1)]
    + [(sy * dy, sx * dx) for dy in (20, 40) for dx in (40, 80) for sy in (1, -1) for sx in (1, -1)]
)


def transplant(img, M, road, marks_m, tile=32):
    import cv2

    if not M.any():
        return img
    H, W = M.shape
    ok = road & ~(cv2.dilate((marks_m | M).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    out = img.copy()
    rest = np.zeros_like(M)
    ys, xs = np.nonzero(M)
    y0, y1, x0, x1 = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)
    for ty in range(y0, y1, tile):
        for tx in range(x0, x1, tile):
            sub = M[ty : ty + tile, tx : tx + tile]
            if not sub.any():
                continue
            yy, xx = np.nonzero(sub)
            yy = yy + ty
            xx = xx + tx
            done = False
            for dy, dx in OFFS:
                y2 = yy + dy
                x2 = xx + dx
                if y2.min() < 0 or x2.min() < 0 or y2.max() >= H or (x2.max() >= W):
                    continue
                if ok[y2, x2].all():
                    out[yy, xx] = img[y2, x2]
                    done = True
                    break
            if not done:
                rest[yy, xx] = True
    return smooth_fill(out, rest) if rest.any() else out


def smooth_fill_ms(img, m, road=None, sigs=(4.0, 12.0, 36.0), t=0.05):
    import cv2

    if not m.any():
        return img
    if road is not None:
        g = img.mean(2)
        rr = road & ~m
        med = float(np.median(g[rr])) if rr.any() else 0.0
        w = (rr & (g > 0.35 * med)).astype(np.float32)
    else:
        w = (~m).astype(np.float32)
    f = img.astype(np.float32)
    L = []
    Wt = []
    if not w.any():
        return img
    G = np.median(f[w > 0], axis=0).astype(np.float32)[None, None, :]
    for sg in sigs:
        num = cv2.GaussianBlur(f * w[..., None], (0, 0), sg)
        den = cv2.GaussianBlur(w, (0, 0), sg)[..., None]
        L.append(num / np.maximum(den, 0.001))
        Wt.append(np.clip(den / t, 0.0, 1.0).astype(np.float32))
    v = G
    for Li, Wi in zip(L[::-1], Wt[::-1]):
        v = Wi * Li + (1.0 - Wi) * v
    out = f.copy()
    out[m] = v[m]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


TF_OFFS = (
    [(0, t * d) for d in (40, 80, 120) for t in (1, -1)]
    + [(t * d, 0) for d in (20, 40) for t in (1, -1)]
    + [(sy * dy, sx * dx) for dy, dx in ((20, 40), (40, 80)) for sy in (1, -1) for sx in (1, -1)]
)


def tex_fill_fast(img, P, road, m):
    import cv2

    low = smooth_fill_ms(img, P, road).astype(np.float32)
    if not P.any():
        return (np.clip(low + 0.5, 0, 255).astype(np.uint8), 0, 0)
    f = img.astype(np.float32)
    hp = f - cv2.GaussianBlur(f, (0, 0), 2.0)
    bl = cv2.GaussianBlur(f, (0, 0), 12.0).mean(2)
    ok = road & ~(cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    H, W = P.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(P.astype(np.uint8), 8)
    idx = np.flatnonzero(P.ravel())
    lp = lab.ravel()[idx]
    yy, xx = (idx // W, idx % W)
    K = n
    cnt = np.bincount(lp, minlength=K).astype(np.float64)
    lowmean = np.zeros(K)
    for c in range(3):
        lowmean += np.bincount(lp, weights=low[..., c].ravel()[idx], minlength=K)
    lowmean = lowmean / (3.0 * np.maximum(cnt, 1))
    best = np.full(K, np.inf)
    bo = np.full(K, -1, int)
    okf = ok.ravel()
    blf = bl.ravel()
    HW = H * W
    for oi, (dy, dx) in enumerate(TF_OFFS):
        y2, x2 = (yy + dy, xx + dx)
        inb = (y2 >= 0) & (y2 < H) & (x2 >= 0) & (x2 < W)
        j = np.where(inb, y2 * W + x2, 0)
        good = inb & okf[j]
        bad = np.bincount(lp, weights=(~good).astype(float), minlength=K) > 0
        bsum = np.bincount(lp, weights=np.where(good, blf[j], 0.0), minlength=K) / np.maximum(cnt, 1)
        d = np.abs(bsum - lowmean)
        d[bad] = np.inf
        upd = d < best
        best[upd] = d[upd]
        bo[upd] = oi
    out = low.copy()
    sel = bo[lp]
    valid = sel >= 0
    ov = np.array(TF_OFFS)[np.maximum(sel, 0)]
    jj = (yy + ov[:, 0]) * W + (xx + ov[:, 1])
    vi = np.flatnonzero(valid)
    outf = out.reshape(-1, 3)
    outf[idx[vi]] = low.reshape(-1, 3)[idx[vi]] + hp.reshape(-1, 3)[jj[vi]]
    nfb = int(sum((1 for i in range(1, n) if bo[i] < 0)))
    return (np.clip(out + 0.5, 0, 255).astype(np.uint8), nfb, n - 1)


def flat_control(img, m, road, rng):
    import cv2

    H, W = m.shape
    A = int(m.sum())
    M = np.zeros_like(m)
    if A == 0:
        return M
    g = img.mean(2).astype(np.float32)
    mu = cv2.blur(g, (15, 15))
    sd = np.sqrt(np.maximum(cv2.blur(g * g, (15, 15)) - mu * mu, 0))
    flat = (
        road
        & (sd <= np.percentile(sd[road], 40))
        & ~(cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    )
    got = 0
    ys, xs = np.nonzero(flat)
    if len(ys) == 0:
        return M
    for _ in range(20000):
        if got >= A:
            break
        w = int(rng.integers(10, 61))
        h = int(rng.integers(3, 13))
        j = int(rng.integers(0, len(ys)))
        y = int(ys[j]) - h // 2
        x0 = int(xs[j]) - w // 2
        if y < 0 or x0 < 0 or y + h > H or (x0 + w > W):
            continue
        if flat[y : y + h, x0 : x0 + w].all() and (not M[y : y + h, x0 : x0 + w].any()):
            M[y : y + h, x0 : x0 + w] = True
            got += h * w
    return M


def main():
    ap = argparse.ArgumentParser()
    for k in ("scenario", "base", "camera", "kinematic", "client", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--fog-v", type=float, default=0.0)
    ap.add_argument("--fog-model", default="S")
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--max-time", type=float, default=30.0)
    ap.add_argument("--stop-hold", type=float, default=2.0)
    ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument("--ad-cuda", default="0")
    ap.add_argument("--io-timeout", type=float, default=900.0)
    ap.add_argument("--keep-ply", action="store_true")
    ap.add_argument("--stock-heading", action="store_true")
    ap.add_argument("--ctrl", default="pp", choices=("pp", "ilqr"), help="Ctrl")
    ap.add_argument("--a-max", type=float, default=3.0)
    ap.add_argument("--jpeg", type=int, default=0, help="Jpeg")
    ap.add_argument("--mark-arm", default="none", choices=("none", "mk", "ct"))
    ap.add_argument("--mark-seed", type=int, default=0)
    ap.add_argument("--line-arm", default="none", choices=("none", "ln", "bl"))
    ap.add_argument("--line-path", default="")
    ap.add_argument("--line-offset", type=float, default=1.8)
    ap.add_argument("--line-width", type=float, default=0.15)
    ap.add_argument("--line-delta", type=float, default=45.0)
    ap.add_argument("--line-seed", type=int, default=0)
    ap.add_argument("--blob-lo", type=float, default=-2.5)
    ap.add_argument("--blob-hi", type=float, default=0.5)
    ap.add_argument("--line-after-fog", action="store_true")
    ap.add_argument("--line-offsets", default="")
    ap.add_argument("--line-color", default="")
    ap.add_argument("--line-mode", default="route", choices=("route", "ego", "bars"))
    ap.add_argument("--bar-step", type=float, default=1.8)
    ap.add_argument("--ego-len", type=float, default=120.0)
    a = ap.parse_args()
    import gymnasium
    import hugsim_env
    from omegaconf import OmegaConf
    from PIL import Image
    from sim.ilqr.lqr import solver_params, warm_start_params
    from sim.ilqr.lqr_solver import ILQRSolver
    from sim.utils.score_calculator import create_rectangle
    import fog_hook
    import ctrl_pp

    MCAMS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")
    if a.mark_arm != "none":
        import cv2

    def demark(obs, k):
        area = {}
        road_f = {}
        for ci, cam in enumerate(MCAMS):
            if cam not in obs["rgb"] or obs["semantic"].get(cam) is None:
                continue
            img = np.ascontiguousarray(obs["rgb"][cam])
            sem = np.asarray(obs["semantic"][cam])
            road = (
                cv2.morphologyEx(
                    (sem == 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)
                )
                > 0
            )
            mk = marks(img, road)
            m = mk
            if a.mark_arm == "ct":
                m = flat_control(img, mk, road, np.random.default_rng((a.mark_seed, k, ci)))
            if k in (0, 30, 60) and cam == "CAM_FRONT":
                Image.fromarray(img).save(
                    os.path.join(out, "frames", f"{k:04d}_premask.jpg"), quality=95
                )
                Image.fromarray((sem.astype(np.int32) * 12 % 256).astype(np.uint8)).save(
                    os.path.join(out, "frames", f"{k:04d}_sem.png")
                )
            obs["rgb"][cam] = tex_fill_fast(img, m, road, mk)[0]
            area[cam] = round(float(m.mean()), 5)
            road_f[cam] = round(float(road.mean()), 4)
            if k in (0, 30, 60) and cam == "CAM_FRONT":
                Image.fromarray(obs["rgb"][cam]).save(
                    os.path.join(out, "frames", f"{k:04d}_postmask.jpg"), quality=95
                )
        return (area, road_f)

    OFFS = [float(q) for q in a.line_offsets.split(",")] if a.line_offsets else [a.line_offset]
    COL = np.array([float(q) for q in a.line_color.split(",")], np.float32) if a.line_color else None
    if a.line_arm != "none":
        from scipy.spatial import cKDTree

        LP = np.asarray(json.load(open(a.line_path)), float)[:, :2]
        seg = np.linalg.norm(np.diff(LP, axis=0), axis=1)
        arc0 = np.concatenate([[0.0], np.cumsum(seg)])
        ns = int(np.ceil(arc0[-1] / 0.1)) + 1
        sa = np.linspace(0.0, arc0[-1], ns)
        LPd = np.stack([np.interp(sa, arc0, LP[:, 0]), np.interp(sa, arc0, LP[:, 1])], 1)
        TG = np.gradient(LPd, axis=0)
        TG /= np.maximum(np.linalg.norm(TG, axis=1, keepdims=True), 1e-09)
        NL = np.stack([-TG[:, 1], TG[:, 0]], 1)
        KD = cKDTree(LPd)
        rngb = np.random.default_rng(a.line_seed)
        RB = 0.35
        nb = int(np.ceil(a.line_width * sa[-1] / (np.pi * RB**2)))
        BC = np.stack([rngb.uniform(0.0, sa[-1], nb), rngb.uniform(a.blob_lo, a.blob_hi, nb)], 1)
        KB = cKDTree(BC)

    def survey(obs, k):
        v2front = E.cam_params["CAM_FRONT"]["v2c"]
        R = {}
        for cam in MCAMS:
            if cam not in obs["rgb"] or obs["semantic"].get(cam) is None:
                continue
            P = E.cam_params[cam]
            it = P["intrinsic"]
            c2w = E.ego @ (v2front @ np.linalg.inv(P["v2c"]) @ E.cam_rect)
            Hh, Ww = (int(it["H"]), int(it["W"]))
            fx = Ww / (2 * np.tan(it["fovx"] / 2))
            fy = Hh / (2 * np.tan(it["fovy"] / 2))
            dep = np.asarray(obs["depth"][cam], np.float64)[::3, ::3]
            sem = np.asarray(obs["semantic"][cam])[::3, ::3]
            vv, uu = np.nonzero((sem == 0) & (dep > 0.5) & (dep < 40.0))
            d = dep[vv, uu]
            vv = vv * 3
            uu = uu * 3
            pc = np.stack([(uu - it["cx"]) * d / fx, (vv - it["cy"]) * d / fy, d], 0)
            pw = c2w[:3, :3] @ pc + c2w[:3, 3:4]
            R[cam] = np.stack([pw[2], -pw[0], d], 1).astype(np.float32)
        np.savez_compressed(os.path.join(out, f"lnsv_{k:02d}.npz"), **R)

    EGO = [None]

    def addline(obs, k):
        area = {}
        v2front = E.cam_params["CAM_FRONT"]["v2c"]
        for cam in MCAMS:
            if cam not in obs["rgb"] or obs["semantic"].get(cam) is None:
                continue
            P = E.cam_params[cam]
            it = P["intrinsic"]
            c2w = E.ego @ (v2front @ np.linalg.inv(P["v2c"]) @ E.cam_rect)
            Hh, Ww = (int(it["H"]), int(it["W"]))
            fx = Ww / (2 * np.tan(it["fovx"] / 2))
            fy = Hh / (2 * np.tan(it["fovy"] / 2))
            dep = np.asarray(obs["depth"][cam], np.float64)
            sem = np.asarray(obs["semantic"][cam])
            vv, uu = np.nonzero((sem == 0) & (dep > 0.5) & (dep < 120.0))
            if len(vv) == 0:
                area[cam] = 0.0
                continue
            d = dep[vv, uu]
            pc = np.stack([(uu - it["cx"]) * d / fx, (vv - it["cy"]) * d / fy, d], 0)
            pw = c2w[:3, :3] @ pc + c2w[:3, 3:4]
            q = np.stack([pw[2], -pw[0]], 1)
            fp = d / fx
            if a.line_mode == "ego":
                eb = EGO[0]
                t0 = np.array([np.cos(eb[6]), np.sin(eb[6])])
                n0 = np.array([-t0[1], t0[0]])
                r = q - np.array([eb[0], eb[1]])
                s = r @ n0
                along = r @ t0
                amax = a.ego_len
            else:
                _, j = KD.query(q)
                r = q - LPd[j]
                s = np.einsum("ij,ij->i", r, NL[j])
                along = sa[j] + np.einsum("ij,ij->i", r, TG[j])
                amax = sa[-1]
            if a.line_arm == "ln" and a.line_mode == "bars":
                hw = max((abs(o) for o in OFFS))
                al = np.clip(
                    (a.line_width / 2 - np.abs(along - a.bar_step * np.round(along / a.bar_step))) / fp
                    + 0.5,
                    0.0,
                    1.0,
                ) * np.clip((hw - np.abs(s)) / fp + 0.5, 0.0, 1.0)
            elif a.line_arm == "ln":
                al = np.max(
                    np.stack(
                        [np.clip((a.line_width / 2 - np.abs(s - o)) / fp + 0.5, 0.0, 1.0) for o in OFFS]
                    ),
                    axis=0,
                )
            else:
                dd, _ = KB.query(np.stack([along, s], 1))
                al = np.clip((RB - dd) / fp + 0.5, 0.0, 1.0)
            al[(along < 0) | (along > amax)] = 0.0
            sel = al > 0
            img = np.asarray(obs["rgb"][cam]).astype(np.float32)
            if COL is None:
                img[vv[sel], uu[sel]] += al[sel, None] * a.line_delta
            else:
                img[vv[sel], uu[sel]] = (1.0 - al[sel, None]) * img[vv[sel], uu[sel]] + al[
                    sel, None
                ] * COL[None, :]
            obs["rgb"][cam] = (
                np.clip(img + 0.5, 0, 255).astype(np.uint8) if sel.any() else obs["rgb"][cam]
            )
            area[cam] = round(float(al.sum()) / (Hh * Ww), 6)
            if k in (0, 30, 60) and cam == "CAM_FRONT":
                Image.fromarray(obs["rgb"][cam]).save(
                    os.path.join(out, "frames", f"{k:04d}_postline.jpg"), quality=95
                )
            if os.environ.get("LN_DEBUG") and k in (18, 48):
                np.savez_compressed(
                    os.path.join(out, f"lndbg_{k:02d}_{cam}.npz"),
                    depth=dep.astype(np.float32),
                    sem=sem,
                    c2w=c2w,
                    fx=fx,
                    fy=fy,
                    cx=float(it["cx"]),
                    cy=float(it["cy"]),
                    s=s.astype(np.float32),
                    along=along.astype(np.float32),
                    al=al.astype(np.float32),
                    vv=vv,
                    uu=uu,
                )
        return area

    def jpeg_rt(img):
        if not a.jpeg:
            return img
        import io

        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", **{} if a.jpeg == 75 else {"quality": a.jpeg})
        buf.seek(0)
        return np.asarray(Image.open(buf).convert("RGB")).copy()

    solver = ILQRSolver(
        solver_params=dataclasses.replace(solver_params, max_solve_time=None),
        warm_start_params=warm_start_params,
    )

    def traj2control(plan, v, steer):
        st = np.zeros((plan.shape[0] + 1, 5))
        st[1:, :2] = plan[:, [1, 0]]
        pa, pb = (0.0, 0.0)
        last = 0.0
        for i, (x, y) in enumerate(plan):
            if a.stock_heading:
                rot = np.arctan2(y - pb, x - pa)
                rot = np.where(rot > np.pi / 2, rot - np.pi, rot)
                rot = np.where(rot < -np.pi / 2, rot + np.pi, rot)
            else:
                rot = np.arctan2(x - pa, y - pb) if np.hypot(x - pa, y - pb) > 0.001 else last
            st[i + 1, 2] = rot
            last = float(rot)
            pa, pb = (x, y)
        u = solver.solve(np.array([0.0, 0.0, 0.0, v, steer]), st)[-1].input_trajectory
        return (float(u[0, 0]), float(u[0, 1]))

    scenario = OmegaConf.load(a.scenario)
    kin = OmegaConf.load(a.kinematic)
    if a.dt:
        kin.dt = a.dt
    cfg = OmegaConf.merge(
        {"scenario": scenario},
        {"base": OmegaConf.load(a.base)},
        {"camera": OmegaConf.load(a.camera)},
        {"kinematic": kin},
    )
    model_path = os.path.join(cfg.base.model_base, cfg.scenario.scene_name)
    cfg.update(OmegaConf.load(os.path.join(model_path, "cfg.yaml")))
    cfg.model_path = model_path
    out = a.out
    os.makedirs(os.path.join(out, "frames"), exist_ok=True)
    dt = float(cfg.kinematic.dt)
    obs_pipe, plan_pipe = (os.path.join(out, "obs_pipe"), os.path.join(out, "plan_pipe"))
    for p in (obs_pipe, plan_pipe):
        if os.path.exists(p):
            os.remove(p)
        os.mkfifo(p)
    V = a.fog_v if a.fog_v and a.fog_v > 0 else None
    rect_down = float(cfg.camera.cam_rect.trans[1]) if "cam_rect" in cfg.camera else 0.0
    rep = {
        "scenario": OmegaConf.to_container(scenario),
        "fog_v": V,
        "fog_model": a.fog_model if V else None,
        "dt": dt,
        "max_time": a.max_time,
        "stop_hold": a.stop_hold,
        "client": a.client,
        "stock_heading": bool(a.stock_heading),
        "ctrl": a.ctrl,
        "a_max": a.a_max,
        "jpeg": a.jpeg,
        "mark_arm": a.mark_arm,
        "mark_seed": a.mark_seed,
        "line_arm": a.line_arm,
        "line_path": a.line_path,
        "line_offset": a.line_offset,
        "line_after_fog": a.line_after_fog,
        "line_offsets": a.line_offsets,
        "line_color": a.line_color,
        "line_width": a.line_width,
        "line_delta": a.line_delta,
        "line_seed": a.line_seed,
        "line_mode": a.line_mode,
        "bar_step": a.bar_step,
        "ego_len": a.ego_len,
        "outcome": None,
        "log": [],
    }
    t_wall = time.time()
    env = gymnasium.make("hugsim_env/HUGSim-v0", cfg=cfg, output=out)
    E = env.unwrapped
    rep["t_load"] = time.time() - t_wall
    flog = open(os.path.join(out, "client.log"), "w")
    proc = subprocess.Popen(["bash", a.client, str(a.ad_cuda), out], stdout=flog, stderr=flog)
    try:
        obs, info = env.reset()
        done = False
        k = 0
        still = 0.0
        outcome = None
        n_max = int(round(a.max_time / dt))
        t_run = time.time()
        while not done:
            mk_area = demark(obs, k) if a.mark_arm != "none" else None
            if os.environ.get("LN_SURVEY") and k % 5 == 0:
                survey(obs, k)
            EGO[0] = info["ego_box"]
            ln_area = addline(obs, k) if a.line_arm != "none" and (not a.line_after_fog) else None
            clear_front = jpeg_rt(obs["rgb"]["CAM_FRONT"].copy())
            if V is not None:
                for cam in list(obs["rgb"].keys()):
                    obs["rgb"][cam] = fog_hook.fog_image(
                        obs["rgb"][cam], obs["depth"][cam], obs["semantic"].get(cam), V, a.fog_model
                    )
            if a.line_arm != "none" and a.line_after_fog:
                ln_area = addline(obs, k)
            if a.jpeg:
                for cam in list(obs["rgb"].keys()):
                    obs["rgb"][cam] = jpeg_rt(obs["rgb"][cam])
            try:
                la = lead_amp(
                    clear_front, obs["rgb"]["CAM_FRONT"], obs["depth"]["CAM_FRONT"], info, V, rect_down
                )
            except Exception as e:
                la = {"err": str(e)[:80]}
            eb = info["ego_box"]
            ego_poly = create_rectangle(eb[0], eb[1], eb[3], eb[4], eb[6])
            gaps = [
                float(ego_poly.distance(create_rectangle(b[0], b[1], b[3], b[4], b[6])))
                for b in info["obj_boxes"]
            ]
            row = {
                "k": k,
                "t": float(info["timestamp"]),
                "v": float(info["ego_velo"]),
                "steer": float(info["ego_steer"]),
                "x": float(eb[0]),
                "y": float(eb[1]),
                "yaw": float(eb[6]),
                "gap": min(gaps) if gaps else None,
                "lead_amp": la,
            }
            if mk_area is not None:
                row["mark"] = mk_area[0]
                row["road"] = mk_area[1]
            if ln_area is not None:
                row["line"] = ln_area
            if k % a.save_every == 0:
                Image.fromarray(obs["rgb"]["CAM_FRONT"]).save(
                    os.path.join(out, "frames", f"{k:04d}.jpg"), quality=95
                )
                if V is not None and k == 0:
                    Image.fromarray(clear_front).save(
                        os.path.join(out, "frames", "0000_clear.jpg"), quality=95
                    )
            payload = pickle.dumps((obs, info))

            def send():
                with open(obs_pipe, "wb") as f:
                    f.write(payload)

            def recv():
                with open(plan_pipe, "rb") as f:
                    return f.read()

            io_with_watchdog(send, proc, a.io_timeout)
            plan = pickle.loads(io_with_watchdog(recv, proc, a.io_timeout))
            if plan is None:
                outcome = "client_none"
                rep["log"].append(row)
                break
            plan = np.asarray(plan, float)
            acc, sr = (
                ctrl_pp.control(
                    plan, float(info["ego_velo"]), float(info["ego_steer"]), dt, a_max=a.a_max
                )
                if a.ctrl == "pp"
                else traj2control(plan, info["ego_velo"], info["ego_steer"])
            )
            row.update({"acc": acc, "steer_rate": sr, "plan": np.round(plan, 3).tolist()})
            rep["log"].append(row)
            obs, _, terminated, _, info = env.step({"acc": acc, "steer_rate": sr})
            k += 1
            eb = info["ego_box"]
            ego_poly = create_rectangle(eb[0], eb[1], eb[3], eb[4], eb[6])
            hit_fg = any(
                (
                    ego_poly.intersects(create_rectangle(b[0], b[1], b[3], b[4], b[6]))
                    for b in info["obj_boxes"]
                )
            )
            still = still + dt if abs(info["ego_velo"]) < 0.1 else 0.0
            if hit_fg:
                outcome = "collision_lead"
            elif info.get("collision"):
                outcome = "collision_background"
            elif terminated:
                outcome = "complete" if info.get("rc", 0) >= 1 else "off_route"
            elif still >= a.stop_hold:
                outcome = "stopped"
            elif k >= n_max:
                outcome = "timeout"
            done = outcome is not None
        gaps = [
            float(ego_poly.distance(create_rectangle(b[0], b[1], b[3], b[4], b[6])))
            for b in info["obj_boxes"]
        ]
        rep["final"] = {
            "t": float(info["timestamp"]),
            "v": float(info["ego_velo"]),
            "x": float(info["ego_box"][0]),
            "y": float(info["ego_box"][1]),
            "gap": min(gaps) if gaps else None,
            "rc": float(info.get("rc", 0.0)),
            "steps": k,
        }
        rep["outcome"] = outcome
        rep["t_run"] = time.time() - t_run
        Image.fromarray(
            obs["rgb"]["CAM_FRONT"]
            if V is None
            else fog_hook.fog_image(
                obs["rgb"]["CAM_FRONT"],
                obs["depth"]["CAM_FRONT"],
                obs["semantic"].get("CAM_FRONT"),
                V,
                a.fog_model,
            )
        ).save(os.path.join(out, "frames", f"{k:04d}_final.jpg"), quality=95)
        try:

            def bye():
                with open(obs_pipe, "wb") as f:
                    f.write(pickle.dumps("Done"))

            io_with_watchdog(bye, proc, 30)
        except Exception as e:
            rep["bye_error"] = str(e)
    except Exception as e:
        rep["outcome"] = "error"
        rep["error"] = f"{type(e).__name__}: {e}"
        rep["traceback"] = traceback.format_exc()
        print(rep["traceback"], flush=True)
    finally:
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
        flog.close()
        for p in (obs_pipe, plan_pipe):
            if os.path.exists(p):
                os.remove(p)
        if not a.keep_ply:
            for p in ("ground.ply", "scene.ply"):
                if os.path.exists(os.path.join(out, p)):
                    os.remove(os.path.join(out, p))
        with open(os.path.join(out, "run.json"), "w") as f:
            json.dump(rep, f)
    fin = rep.get("final", {})
    print(
        f"RUN_DONE outcome={rep['outcome']} steps={fin.get('steps')} v_end={fin.get('v')} gap_end={fin.get('gap')} load {rep.get('t_load', 0):.0f}s run {rep.get('t_run', 0):.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
