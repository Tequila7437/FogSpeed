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

POLICY_CAMS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")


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
    ap.add_argument("--fluct", type=float, default=0.0, help="Fluct")
    ap.add_argument("--fluct-seed", type=int, default=0)
    ap.add_argument("--dehaze", default="none", choices=("none", "dcp", "oracle"))
    ap.add_argument("--yield-thr", type=float, default=0.5)
    ap.add_argument("--yield-hold", type=float, default=2.0)
    ap.add_argument("--yield-off", type=float, default=0.0)
    ap.add_argument("--yield-ramp", type=float, default=2.0)
    ap.add_argument("--map-ref", default="")
    ap.add_argument("--map-alpha", type=float, default=0.0)
    ap.add_argument("--loc-noise", type=int, default=1)
    ap.add_argument("--noise-seed", type=int, default=0)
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
    import dehaze_hook
    import map_lat
    import maplane_ref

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
    FL = {}

    def fluct_field(shape, V, depth, semantic, seed):
        from scipy.ndimage import gaussian_filter

        H, W = shape
        sc = W / 1600.0
        if (H, W) not in FL:
            f0 = gaussian_filter(
                np.random.default_rng(2891).standard_normal((H + 200, W + 200)), 3.0 * sc
            )
            b0 = (gaussian_filter(f0, 2.0 * sc) - gaussian_filter(f0, 16.0 * sc))[100:-100, 100:-100]
            FL[H, W] = float(b0.std())
        d = depth.astype(np.float64)
        d = np.where(~np.isfinite(d) | (d <= 0), 400.0, d)
        if semantic is not None:
            d = np.where(semantic == 10, 400.0, d)
        t = np.exp(-(3.912 / V) * d)
        kk = np.sqrt(np.clip(1 - t**2, 0, 1))
        F = (
            a.fluct
            * kk
            * gaussian_filter(np.random.default_rng(seed).standard_normal((H, W)), 3.0 * sc)
            / FL[H, W]
        )
        band = gaussian_filter(F, 2.0 * sc) - gaussian_filter(F, 16.0 * sc)
        return (F, float(band.std()))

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
        "fluct": a.fluct,
        "fluct_seed": a.fluct_seed,
        "dehaze": a.dehaze,
        "outcome": None,
        "log": [],
    }
    REF = None
    NOISE = None
    if a.map_alpha > 0:
        REF = maplane_ref.load_ref(a.map_ref)
        NOISE = map_lat.LocNoise(a.noise_seed, dt=dt, on=bool(a.loc_noise))
        rep["map"] = {
            "map_ref": a.map_ref,
            "alpha": a.map_alpha,
            "loc_noise": a.loc_noise,
            "noise_seed": a.noise_seed,
            "ref_points": int(len(REF)),
        }
        if a.yield_off > 0:
            rep["map"]["yield"] = {
                "thr": a.yield_thr,
                "hold": a.yield_hold,
                "off": a.yield_off,
                "ramp": a.yield_ramp,
            }
    YS = {"t_park": None, "t_last_yield": None}

    def last_q(k_now):
        try:
            with open(os.path.join(out, "client_log.jsonl"), "rb") as f:
                f.seek(0, 2)
                n = f.tell()
                f.seek(max(0, n - 65536))
                last = f.read().splitlines()[-1]
            c = json.loads(last)
            if c.get("k") == k_now and isinstance(c.get("gov"), dict) and c["gov"].get("q"):
                return c["gov"]["q"]
        except Exception:
            return None
        return None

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
            clear_front = jpeg_rt(obs["rgb"]["CAM_FRONT"].copy())
            if V is not None:
                for cam in list(obs["rgb"].keys()):
                    obs["rgb"][cam] = fog_hook.fog_image(
                        obs["rgb"][cam], obs["depth"][cam], obs["semantic"].get(cam), V, a.fog_model
                    )
            fl_band = None
            if a.dehaze != "none":
                for ci, cam in enumerate(sorted(obs["rgb"].keys())):
                    if cam not in POLICY_CAMS:
                        continue
                    if V is not None and a.fluct > 0:
                        Fd, bs = fluct_field(
                            obs["rgb"][cam].shape[:2],
                            V,
                            obs["depth"][cam],
                            obs["semantic"].get(cam),
                            [a.fluct_seed, ci, k],
                        )
                        obs["rgb"][cam] = np.clip(
                            np.rint(obs["rgb"][cam].astype(np.float64) + Fd[:, :, None]), 0, 255
                        ).astype(np.uint8)
                        if cam == "CAM_FRONT":
                            fl_band = bs
                    if a.dehaze == "dcp" or V is not None:
                        obs["rgb"][cam] = dehaze_hook.apply(
                            obs["rgb"][cam],
                            a.dehaze,
                            obs["depth"][cam],
                            obs["semantic"].get(cam),
                            V,
                            a.fog_model,
                        )
            if a.jpeg:
                for cam in list(obs["rgb"].keys()):
                    obs["rgb"][cam] = jpeg_rt(obs["rgb"][cam])
            try:
                la = lead_amp(
                    clear_front, obs["rgb"]["CAM_FRONT"], obs["depth"]["CAM_FRONT"], info, V, rect_down
                )
            except Exception as e:
                la = {"err": str(e)[:80]}
            if a.dehaze == "none" and V is not None and (a.fluct > 0):
                for ci, cam in enumerate(sorted(obs["rgb"].keys())):
                    if cam not in POLICY_CAMS:
                        continue
                    Fd, bs = fluct_field(
                        obs["rgb"][cam].shape[:2],
                        V,
                        obs["depth"][cam],
                        obs["semantic"].get(cam),
                        [a.fluct_seed, ci, k],
                    )
                    obs["rgb"][cam] = np.clip(
                        np.rint(obs["rgb"][cam].astype(np.float64) + Fd[:, :, None]), 0, 255
                    ).astype(np.uint8)
                    if cam == "CAM_FRONT":
                        fl_band = bs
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
                "fl_band": fl_band,
            }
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
            if REF is not None:
                ebm = info["ego_box"]
                pose_est, outage = NOISE.step((float(ebm[0]), float(ebm[1]), float(ebm[6])))
                n_used = 0
                raw = plan.copy()
                alpha_eff = a.map_alpha
                if a.yield_off > 0:
                    t_now = float(info["timestamp"])
                    q = last_q(k)
                    s2 = float(q[1][0]) if q else None
                    if s2 is not None and s2 > a.yield_thr:
                        YS["t_park"] = t_now
                    o0 = map_lat.ref_lateral_at(map_lat.to_ego(REF, pose_est), np.array([0.0]))[0]
                    yld = bool(
                        YS["t_park"] is not None
                        and t_now - YS["t_park"] < a.yield_hold - 1e-09
                        or (np.isfinite(o0) and abs(o0) > a.yield_off)
                    )
                    if yld:
                        YS["t_last_yield"] = t_now
                        alpha_eff = 0.0
                    elif YS["t_last_yield"] is not None:
                        alpha_eff = a.map_alpha * min(1.0, (t_now - YS["t_last_yield"]) / a.yield_ramp)
                    row.update(
                        {
                            "s2": s2,
                            "yield": yld,
                            "off0": None if not np.isfinite(o0) else round(float(o0), 6),
                            "alpha_eff": round(float(alpha_eff), 6),
                        }
                    )
                if not outage and np.any(plan != 0) and (alpha_eff > 0):
                    plan, n_used = map_lat.blend_plan(plan, REF, pose_est, alpha_eff)
                row.update(
                    {
                        "map_n": int(n_used),
                        "outage": bool(outage),
                        "e_lat": round(NOISE.e_lat, 6),
                        "e_yaw": round(NOISE.e_yaw, 8),
                        "pose_est": [float(q) for q in pose_est],
                        "plan_raw": np.round(raw, 3).tolist(),
                    }
                )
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
