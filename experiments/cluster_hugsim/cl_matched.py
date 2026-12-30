"""Matched policy runs. Ground-truth objects stay on the scoring side of the pipe."""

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
    ap.add_argument("--ctrl", default="pp", choices=("pp", "ilqr", "e6"), help="Ctrl")
    ap.add_argument("--a-max", type=float, default=3.0)
    ap.add_argument("--jpeg", type=int, default=0, help="Jpeg")
    ap.add_argument("--fluct", type=float, default=0.0, help="Fluct")
    ap.add_argument("--fluct-seed", type=int, default=0)
    ap.add_argument("--dehaze", default="none", choices=("none", "dcp", "oracle"))
    ap.add_argument("--v-cap", type=float, default=0.0)
    ap.add_argument("--read-gov", type=float, default=0.0)
    ap.add_argument("--obs-gov", type=float, default=0.0)
    ap.add_argument("--gov-law", default="g4", choices=("g4", "g8"))
    ap.add_argument("--a-env", type=float, default=3.0)
    ap.add_argument("--lead", type=float, default=0.0)
    ap.add_argument("--bias", type=float, default=0.0)
    ap.add_argument("--v-rel", type=float, default=0.0)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--model", required=True, choices=("ltf", "uniad", "drivor"))
    ap.add_argument("--cache", required=True)
    ap.add_argument("--cache-version", required=True)
    a = ap.parse_args()
    inputs = POLICY_CAMS
    if a.model == "drivor":
        inputs = inputs + ("CAM_BACK",)
    if a.model == "uniad":
        inputs = inputs + ("CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
    import gymnasium
    import hugsim_env
    from omegaconf import OmegaConf
    from PIL import Image
    from sim.ilqr.lqr import solver_params, warm_start_params
    from sim.ilqr.lqr_solver import ILQRSolver
    from sim.utils.score_calculator import create_rectangle
    import fog_hook
    import ctrl_pp
    import ctrl_pp_e6
    import dehaze_hook

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "clients"))
    from response import Response, profile
    from frame_cache import FrameCache

    settings = profile(a.arm, int(a.fog_v or 0))
    response = Response(a.arm, a.obs_gov, a.a_env, settings)
    SRV = os.environ.get("ALP_SRV", "") if settings["observe"] else ""
    if settings["observe"] and not (SRV and os.path.exists(os.path.join(SRV, "ready"))):
        raise ValueError("Missing observer process")
    QNPZ = os.path.join(os.environ.get("TMPDIR", SRV), f"vq_{os.getpid()}.npz")
    QCAMS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")
    QS = [
        "Can you see a vehicle ahead in our lane? Answer yes or no.",
        "Is there a parked vehicle at the side of the road ahead? Answer yes or no.",
    ]

    cache = FrameCache(a.cache, QS, settings["front"], a.cache_version) if settings["observe"] else None

    def obs_ask(obs, k, veto_only=True):
        np.savez(QNPZ, **{c: np.ascontiguousarray(obs["rgb"][c]) for c in QCAMS})
        with open(os.path.join(SRV, "req"), "w") as f:
            f.write(
                json.dumps(
                    {
                        "npz": QNPZ,
                        "questions": QS,
                        "k": k,
                        "front": settings["front"],
                        "veto_only": veto_only,
                    }
                )
                + "\n"
            )
        with open(os.path.join(SRV, "resp"), "r") as f:
            r = json.loads(f.readline())
        if r.get("err") or r.get("k") != k or len(r.get("q", [])) != 2:
            raise RuntimeError(f"Unexpected observer response: {r}")
        return r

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
        "v_cap": a.v_cap,
        "read_gov": a.read_gov,
        "obs_gov": a.obs_gov,
        "settings": settings,
        "arm": a.arm,
        "policy": a.model,
        "inputs": inputs,
        "outcome": None,
        "log": [],
    }
    if response.law is not None:
        rep["gov_law"] = dict(
            law="g8",
            a_env=response.law.a_env,
            lead=response.law.lead,
            bias=response.law.bias,
            v_rel=response.law.v_rel,
        )
    t_wall = time.time()
    env = gymnasium.make("hugsim_env/HUGSim-v0", cfg=cfg, output=out)
    E = env.unwrapped
    rep["t_load"] = time.time() - t_wall
    flog = open(os.path.join(out, "client.log"), "w")
    proc = subprocess.Popen(["bash", a.client, str(a.ad_cuda), out], stdout=flog, stderr=flog)
    try:
        steering_helper = None
        if "FOGSPEED_STEERING" in os.environ:
            import steering

            steering_helper = steering.active()
            rep["steering"] = os.environ["FOGSPEED_STEERING"]
        obs, info = env.reset()
        done = False
        k = 0
        still = 0.0
        outcome = None
        v_cmd = None
        n_max = int(round(a.max_time / dt))
        t_run = time.time()
        t_seen = None
        latched = False
        LAW = None
        while not done:
            planning = k % 5 == 0
            visible = inputs if planning else QCAMS if response.ask(k) else ("CAM_FRONT",)
            clear_front = jpeg_rt(obs["rgb"]["CAM_FRONT"].copy())
            if V is not None:
                for cam in visible:
                    obs["rgb"][cam] = fog_hook.fog_image(
                        obs["rgb"][cam], obs["depth"][cam], obs["semantic"].get(cam), V, a.fog_model
                    )
            fl_band = None
            if a.dehaze != "none":
                for ci, cam in enumerate(sorted(obs["rgb"].keys())):
                    if cam not in visible:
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
                for cam in visible:
                    obs["rgb"][cam] = jpeg_rt(obs["rgb"][cam])
            try:
                la = lead_amp(
                    clear_front, obs["rgb"]["CAM_FRONT"], obs["depth"]["CAM_FRONT"], info, V, rect_down
                )
            except Exception as e:
                la = {"err": str(e)[:80]}
            if a.dehaze == "none" and V is not None and (a.fluct > 0):
                for ci, cam in enumerate(sorted(obs["rgb"].keys())):
                    if cam not in visible:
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
            result = None
            if response.ask(k):
                result = cache.answer(obs, k, obs_ask)
                if result["shape"][0] != (1 if settings["front"] else 3):
                    raise ValueError("Wrong camera count")
                if k == settings["switch"]:
                    repeated = obs_ask(obs, k, False)
                    if result["q"][1] is None:
                        assert result["q"][0][0] <= 0
                        row["veto_check"] = repeated["q"][1]
                        repeated["q"][1] = None
                    if repeated["q"] != result["q"] or repeated["shape"] != result["shape"]:
                        raise RuntimeError("Frozen observer disagrees on identical input")
                    row["vq_repeat"] = repeated["q"]
            info_c = response.before(row, info, result)
            rgb = {name: obs["rgb"][name] for name in inputs} if planning else {}
            keys = (
                "timestamp",
                "ego_box",
                "ego_velo",
                "ego_steer",
                "command",
                "accelerate",
                "steer_rate",
                "ego_pos",
                "ego_rot",
                "cam_params",
                "clear_previous_bev",
            )
            state = {name: info_c[name] for name in keys if name in info_c}
            payload = pickle.dumps(({"rgb": rgb}, state))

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
            if plan.shape != (6, 2) or not np.isfinite(plan).all():
                raise ValueError("Invalid waypoints")
            plan = response.after(row, plan)
            acc, sr = (
                (ctrl_pp_e6 if a.ctrl == "e6" else ctrl_pp).control(
                    plan, float(info["ego_velo"]), float(info["ego_steer"]), dt, a_max=a.a_max
                )
                if a.ctrl in {"pp", "e6"}
                else traj2control(plan, info["ego_velo"], info["ego_steer"])
            )
            if steering_helper is not None:
                acc, sr = steering.control(steering_helper, obs, info, row, plan, acc, sr)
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
        if cache is not None and rep["outcome"] not in ("client_none", "error", None):
            cache.save(a.model + "_" + os.path.basename(out))
        if settings["observe"] and os.path.exists(QNPZ):
            os.remove(QNPZ)
    fin = rep.get("final", {})
    print(
        f"RUN_DONE outcome={rep['outcome']} steps={fin.get('steps')} v_end={fin.get('v')} gap_end={fin.get('gap')} load {rep.get('t_load', 0):.0f}s run {rep.get('t_run', 0):.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
