import argparse
import copy
import json
import math
import os
import pickle
import sys
import time
import traceback
import numpy as np

CAMS = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]
OPENCV2IMU = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
OPENCV2LIDAR = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
MEAN_BGR = np.array([103.53, 116.28, 123.675], dtype=np.float32)
VEH = {0, 1, 2, 3, 4}
DT = 0.1


def fov2focal(fov, pixels):
    return pixels / (2 * math.tan(fov / 2))


def intrinsic(d):
    K = np.eye(4)
    K[0, 0], K[1, 1] = (fov2focal(d["fovx"], d["W"]), fov2focal(d["fovy"], d["H"]))
    K[0, 2], K[1, 2] = (d["cx"], d["cy"])
    return K


def parse(obs, info, rgb_as_is, box_type, acc_x=None, velo=None):
    import cv2
    import torch
    from scipy.spatial.transform import Rotation as SCR

    imu_rot = np.array([0, 0, -info["ego_rot"][1]], dtype=np.float32)
    lidar_rot = np.array([0, 0, info["ego_rot"][1]], dtype=np.float32)
    imgs, l2imgs, shapes = ([], [], [])
    for cam in CAMS:
        im = cv2.resize(np.ascontiguousarray(obs["rgb"][cam]), (1600, 900))
        if not rgb_as_is:
            im = im[:, :, ::-1]
        x = im.astype(np.float32) - MEAN_BGR
        pad = np.zeros((928, 1600, 3), np.float32)
        pad[:900] = x
        shapes.append((928, 1600, 3))
        imgs.append(torch.from_numpy(pad).permute(2, 0, 1))
        K = intrinsic(info["cam_params"][cam]["intrinsic"])
        K2 = K.copy()
        K2[0, 0] *= 2
        K2[0, 2] *= 2
        K2[1, 1] *= 2
        K2[1, 2] *= 2
        l2imgs.append(K2 @ info["cam_params"][cam]["l2c"])
    f2w = np.eye(4)
    f2w[:3, :3] = SCR.from_euler("XYZ", info["ego_rot"]).as_matrix()
    f2w[:3, 3] = info["ego_pos"]
    l2g_r = SCR.from_euler("XYZ", lidar_rot).as_matrix()
    l2g_t = OPENCV2LIDAR @ f2w[:3, 3]
    can_bus = np.zeros(18)
    can_bus[:3] = OPENCV2IMU @ f2w[:3, 3]
    can_bus[2] = 0
    can_bus[3:7] = SCR.from_euler("XYZ", imu_rot).as_quat()[[3, 0, 1, 2]]
    acc_mode = os.environ.get("UNI_ACC", "full")
    if acc_mode != "zero":
        can_bus[7:10] = np.array(
            [float(info.get("accelerate", 0.0)) if acc_mode == "full" else 0.0, 0.0, 9.8]
        )
    if acc_x is not None:
        can_bus[7:10] = np.array([float(acc_x), 0.0, 9.8])
    can_bus[10:13] = np.array([0, 0, -info["steer_rate"]])
    can_bus[13:16] = np.array([info["ego_velo"] if velo is None else float(velo), 0, 0])
    yaw = float(imu_rot[2])
    if yaw < 0:
        yaw += 2 * np.pi
    can_bus[-2] = yaw
    can_bus[-1] = yaw / np.pi * 180
    l2g_meta = (
        SCR.from_euler("XYZ", [0.0, 0.0, np.pi / 2 - float(imu_rot[2])]).as_matrix().astype(np.float32)
    )
    meta = {
        "scene_token": "hugsim",
        "can_bus": can_bus,
        "l2g_r_mat": l2g_meta,
        "img_shape": shapes,
        "ori_shape": [(900, 1600, 3)] * 6,
        "pad_shape": shapes,
        "batch_input_shape": (928, 1600),
        "scale_factor": 1.0,
        "lidar2img": l2imgs,
        "box_type_3d": box_type,
        "sample_idx": "0",
        "pts_filename": "hugsim",
    }
    return (
        torch.stack(imgs)[None].cuda(),
        [meta],
        torch.tensor(l2g_t).float().cuda(),
        torch.tensor(l2g_r).float().cuda(),
        float(info["timestamp"]),
        [torch.tensor([int(info["command"])]).cuda()],
    )


def seg_nogt(head, feats, img_metas, rescale=True):
    pred = head(feats)
    res = head.get_bboxes(
        pred["outputs_classes"],
        pred["outputs_coords"],
        pred["enc_outputs_class"],
        pred["enc_outputs_coord"],
        pred["args_tuple"],
        pred["reference"],
        img_metas,
        rescale=rescale,
    )
    return [{"pts_bbox": r, "args_tuple": pred["args_tuple"]} for r in res]


def occ_nogt(head, bev, outs):
    import torch

    q = head.merge_queries(outs, head.detach_query_pos)
    _, logits = head(bev, ins_query=q)
    s = logits[:, :, : 1 + head.n_future].sigmoid()
    if head.test_with_track_score:
        s = s * outs["track_scores"].to(s)[:, :, None, None, None]
    return {"seg_out": (s.max(1)[0] > head.test_seg_thresh).long().unsqueeze(2)}


HOOK = {"mode": None, "k": 1.0, "orig": None}


def mlp_pre_hook(module, inp):
    if HOOK["mode"] is None:
        return None
    x = inp[0].clone()
    if HOOK["mode"] == "restore":
        x[:, :3] = x.new_tensor(np.asarray(HOOK["orig"], dtype=np.float64))[None]
    elif HOOK["mode"] == "scale":
        x[:, :3] = x[:, :3] * HOOK["k"]
    return (x,)


def uniad_forward(
    model, img, img_metas, l2g_t, l2g_r, ts, command, first, dscale=1.0, hook=None, hook_k=1.0, dvec=None
):
    import torch

    m0 = img_metas[0]
    pf = model.prev_frame_info
    if first:
        pf["prev_bev"] = None
    pf["scene_token"] = m0["scene_token"]
    pos = copy.deepcopy(m0["can_bus"][:3])
    ang = copy.deepcopy(m0["can_bus"][-1])
    if first:
        m0["can_bus"][:3] = 0
        m0["can_bus"][-1] = 0
    else:
        m0["can_bus"][:3] -= pf["prev_pos"]
        m0["can_bus"][-1] -= pf["prev_angle"]
    pf["prev_pos"] = pos
    pf["prev_angle"] = ang
    if dvec is not None and (not first):
        m0["can_bus"][:3] = np.asarray(dvec, dtype=np.float64)
    HOOK["orig"] = copy.deepcopy(m0["can_bus"][:3])
    HOOK["mode"] = hook
    HOOK["k"] = float(hook_k)
    if dscale != 1.0:
        m0["can_bus"][:3] = m0["can_bus"][:3] * float(dscale)
    try:
        return _uniad_forward_rest(model, img, img_metas, l2g_t, l2g_r, ts, command)
    finally:
        HOOK["mode"] = None


def _uniad_forward_rest(model, img, img_metas, l2g_t, l2g_r, ts, command):
    import torch

    m0 = img_metas[0]
    rt = model.simple_test_track(
        img, l2g_t, l2g_r, img_metas, torch.tensor(ts, dtype=torch.float64, device=img.device)
    )
    rt[0] = model.upsample_bev_if_tiny(rt[0])
    bev = rt[0]["bev_embed"]
    rs = seg_nogt(model.seg_head, bev, img_metas, rescale=True)
    _, om = model.motion_head.forward_test(bev, outs_track=rt[0], outs_seg=rs[0])
    om["bev_pos"] = rt[0]["bev_pos"]
    if om["track_query"].shape[1] == 0:
        oc = {
            "seg_out": torch.zeros(
                (1, 1 + model.occ_head.n_future, 1, *model.occ_head.bev_size),
                dtype=torch.long,
                device=img.device,
            )
        }
    else:
        oc = occ_nogt(model.occ_head, bev, om)
    rp = model.planning_head.forward_test(bev, om, oc, command)
    return (rt[0], rp)


def snap(model):
    import torch

    c = lambda x: x.clone() if isinstance(x, torch.Tensor) else copy.deepcopy(x)
    return {
        "tti": copy.deepcopy(model.test_track_instances),
        "timestamp": c(model.timestamp),
        "scene_token": getattr(model, "scene_token", None),
        "prev_bev": c(model.prev_bev),
        "l2g_t": c(model.l2g_t),
        "l2g_r_mat": c(model.l2g_r_mat),
        "max_obj_id": model.track_base.max_obj_id,
        "pf": {k: c(v) for k, v in model.prev_frame_info.items()},
    }


def restore(model, st):
    import torch

    c = lambda x: x.clone() if isinstance(x, torch.Tensor) else copy.deepcopy(x)
    model.test_track_instances = copy.deepcopy(st["tti"])
    model.timestamp = c(st["timestamp"])
    model.scene_token = st["scene_token"]
    model.prev_bev = c(st["prev_bev"])
    model.l2g_t = c(st["l2g_t"])
    model.l2g_r_mat = c(st["l2g_r_mat"])
    model.track_base.max_obj_id = st["max_obj_id"]
    model.prev_frame_info = {k: c(v) for k, v in st["pf"].items()}


def waypoints(plan, pose, t):
    tq = t + 0.5 * np.arange(1, 7)
    T, XY = (plan["t"], plan["xy"])
    xw = np.interp(tq, T, XY[:, 0])
    yw = np.interp(tq, T, XY[:, 1])
    over = tq > T[-1]
    if over.any():
        vel = (XY[-1] - XY[-2]) / (T[-1] - T[-2])
        xw[over] = XY[-1, 0] + vel[0] * (tq[over] - T[-1])
        yw[over] = XY[-1, 1] + vel[1] * (tq[over] - T[-1])
    c, s = (np.cos(pose[2]), np.sin(pose[2]))
    dx, dy = (xw - pose[0], yw - pose[1])
    return np.stack([-(-s * dx + c * dy), c * dx + s * dy], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--config", default="projects/configs/stage2_e2e/base_e2e.py")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--replan-every", type=int, default=5)
    ap.add_argument("--rgb-as-is", type=int, default=0)
    ap.add_argument("--probes", default="")
    ap.add_argument("--gov", default="none", choices=["none", "rg", "rgd", "rgi", "rgb"])
    ap.add_argument("--venv", type=float, default=0.0)
    ap.add_argument("--ki", type=float, default=1.0)
    ap.add_argument("--dmax", type=float, default=4.0)
    ap.add_argument("--perturb", type=int, default=0, choices=[0, 1])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    probes = [q for q in a.probes.split(",") if q]
    if a.gov != "rgb" or a.venv <= 0 or probes:
        raise SystemExit("Recording requires --gov rgb and --venv with probes disabled")
    if probes and a.gov == "none":
        raise SystemExit("Probes require active speed control")
    for q in probes:
        if q not in ("vd", "d0", "bev0", "vr1", "nat"):
            raise SystemExit(f"Unknown probe {q}")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from p01_ops import cap_waypoints
    from ltf_client_rec import schedule, jpeg_rt

    win = schedule(a.seed) if a.perturb else []
    rec_dir = os.path.join(a.output, "rec")
    os.makedirs(rec_dir, exist_ok=True)
    n_rec = 0
    print(f"Perturbation window {win}", flush=True)
    import importlib
    import torch
    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmdet3d.models import build_model
    from mmdet3d.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes

    sys.path.insert(0, os.getcwd())
    cfg = Config.fromfile(a.config)
    if getattr(cfg, "plugin", False):
        importlib.import_module(cfg.plugin_dir.rstrip("/").replace("/", "."))
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    t0 = time.time()
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, a.ckpt, map_location="cpu")
    model = model.cuda().eval()
    print(f"model loaded in {time.time() - t0:.0f}s", flush=True)
    mlps = [m for n, m in model.named_modules() if n.endswith("can_bus_mlp")]
    if len(mlps) != 1:
        raise SystemExit(f"Found {len(mlps)} can_bus_mlp modules, expected one")
    mlps[0].register_forward_pre_hook(mlp_pre_hook)
    print("Attached the can_bus_mlp hook", flush=True)
    print(f"Speed control {a.gov} | cap={a.venv} ki={a.ki} dmax={a.dmax} probes={probes}", flush=True)
    print(
        f"UniAD settings | UNI_ACC={os.environ.get('UNI_ACC', 'full')} UNIAD_SHIFT_FIX={os.environ.get('UNIAD_SHIFT_FIX', '0')} rgb_as_is={a.rgb_as_is} replan={a.replan_every}",
        flush=True,
    )
    obs_pipe = os.path.join(a.output, "obs_pipe")
    plan_pipe = os.path.join(a.output, "plan_pipe")
    log = open(os.path.join(a.output, "client_log.jsonl"), "w")
    plan = None
    k = 0
    n_plan = 0
    t_prev = None
    v_cmd = None
    dlt = 0.0
    s_virt = 0.0
    u_last = None
    pos_prev = None
    while True:
        with open(obs_pipe, "rb") as pipe:
            raw = pickle.loads(pipe.read())
        if isinstance(raw, str) and raw == "Done":
            print(f"Saved {n_rec} frames", flush=True)
            break
        try:
            obs, info = raw
            t = float(info["timestamp"])
            eb = info["ego_box"]
            pose = (float(eb[0]), float(eb[1]), float(eb[6]))
            v = float(info["ego_velo"])
            a_act = float(info.get("accelerate", 0.0))
            obs_raw = obs
            obs = {"rgb": {c: jpeg_rt(obs_raw["rgb"][c]) for c in CAMS}}
            if t_prev is not None and abs(t - t_prev - DT) > 0.001:
                raise RuntimeError(f"Expected a {DT} s simulation step, got timestamps {t_prev} and {t}")
            t_prev = t
            rec = {"k": k, "t": t, "v": v, "kind": "hold"}
            if a.gov != "none":
                v_cmd = (
                    v
                    if v_cmd is None
                    else max(a.venv, v_cmd - 3.0 * DT)
                    if v_cmd > a.venv
                    else min(a.venv, v_cmd + 1.0 * DT)
                )
                if a.gov == "rgi":
                    dlt = min(a.dmax, max(0.0, dlt + a.ki * (v_cmd - v) * DT))
                v_read = v_cmd + (dlt if a.gov == "rgi" else 0.0)
                rec["gov"] = [v, v_cmd, dlt, v_read]
                gkw = {"velo": v_read, "acc_x": 0.0}
            else:
                v_read = v
                gkw = {}
            if k >= 1:
                s_virt += v_read * DT
            if plan is None or k - plan["k"] >= a.replan_every:
                ti = time.time()
                pr = {}
                s_use = s_virt
                s_virt = 0.0
                with torch.no_grad():
                    if not hasattr(model, "scene_token"):
                        model.scene_token = None
                    if not hasattr(model, "timestamp"):
                        model.timestamp = None
                    if not hasattr(model, "prev_bev"):
                        model.prev_bev = None
                    st0 = snap(model)
                    first = n_plan == 0
                    img, metas, l2g_t, l2g_r, ts, cmd = parse(
                        obs, info, a.rgb_as_is, LiDARInstance3DBoxes, **gkw
                    )
                    pos_now = np.array(metas[0]["can_bus"][:3], dtype=np.float64)
                    psi = -float(info["ego_rot"][1])
                    u_h = np.array([math.cos(psi), math.sin(psi), 0.0])
                    d_act = None
                    cos_h = None
                    if pos_prev is not None:
                        d_act = pos_now - pos_prev
                        nd = float(np.linalg.norm(d_act[:2]))
                        if nd > 0.05:
                            u_last = d_act / nd
                            cos_h = float(np.dot(u_last, u_h))
                    unit = u_last if u_last is not None else u_h
                    dv = s_use * unit
                    pos_prev = pos_now
                    for q in probes:
                        restore(model, st0)
                        kw = dict(gkw)
                        fk = {}
                        if q == "vd":
                            fk = {"dvec": dv}
                        elif q == "d0":
                            fk = {"dvec": np.zeros(3)}
                        elif q == "bev0":
                            model.prev_bev = None
                        elif q == "vr1":
                            kw["velo"] = v_read + 1.0
                        elif q == "nat":
                            kw = {}
                        pb0 = model.prev_bev is None
                        img, metas, l2g_t, l2g_r, ts, cmd = parse(
                            obs, info, a.rgb_as_is, LiDARInstance3DBoxes, **kw
                        )
                        trk_p, rp_p = uniad_forward(
                            model, img, metas, l2g_t, l2g_r, ts, cmd, first=first, **fk
                        )
                        pr[q] = {
                            "traj": np.round(
                                rp_p["sdc_traj"][0].detach().float().cpu().numpy().reshape(-1, 2)[:6], 3
                            ).tolist(),
                            "n_trk": int(len(trk_p["boxes_3d"].tensor)),
                            "dp": [float(z) for z in metas[0]["can_bus"][:3]],
                            "cb_v": float(metas[0]["can_bus"][13]),
                            "cb_acc": float(metas[0]["can_bus"][7]),
                            "pbev0": pb0,
                        }
                    restore(model, st0)
                    if a.gov == "rgb":
                        model.prev_bev = None
                    dbev0 = model.prev_bev is None
                    img, metas, l2g_t, l2g_r, ts, cmd = parse(
                        obs, info, a.rgb_as_is, LiDARInstance3DBoxes, **gkw
                    )
                    cb_acc = float(metas[0]["can_bus"][7])
                    cb_v = float(metas[0]["can_bus"][13])
                    trk, rp = uniad_forward(
                        model,
                        img,
                        metas,
                        l2g_t,
                        l2g_r,
                        ts,
                        cmd,
                        first=first,
                        dvec=dv if a.gov == "rgd" else None,
                    )
                    cb_dp = [float(z) for z in metas[0]["can_bus"][:3]]
                inf = {
                    "ego_rot": [float(z) for z in info["ego_rot"]],
                    "ego_pos": [float(z) for z in info["ego_pos"]],
                    "accelerate": float(info.get("accelerate", 0.0)),
                    "steer_rate": float(info["steer_rate"]),
                    "ego_velo": float(info["ego_velo"]),
                    "timestamp": float(info["timestamp"]),
                    "command": int(info["command"]),
                    "cam_params": {
                        c: {
                            "intrinsic": {
                                q: float(w) for q, w in info["cam_params"][c]["intrinsic"].items()
                            },
                            "l2c": np.asarray(info["cam_params"][c]["l2c"], float).tolist(),
                        }
                        for c in CAMS
                    },
                }
                sem = [obs_raw.get("semantic", {}).get(c) for c in CAMS]
                np.savez_compressed(
                    os.path.join(rec_dir, f"{k:04d}.npz"),
                    rgb=np.stack([obs_raw["rgb"][c] for c in CAMS]),
                    depth=np.stack([obs_raw["depth"][c] for c in CAMS]).astype(np.float16),
                    sem=np.stack(
                        [
                            s_ if s_ is not None else np.zeros(obs_raw["rgb"][c].shape[:2], np.uint8)
                            for s_, c in zip(sem, CAMS)
                        ]
                    ).astype(np.uint8),
                    has_sem=np.array([s_ is not None for s_ in sem]),
                    info=json.dumps(inf),
                    gkw=json.dumps(gkw),
                    can_bus_used=np.asarray(metas[0]["can_bus"], np.float64),
                    first=first,
                    k=k,
                    t=t,
                    v=v,
                )
                n_rec += 1
                traj = rp["sdc_traj"][0].detach().float().cpu().numpy().reshape(-1, 2)[:6]
                c, s = (np.cos(pose[2]), np.sin(pose[2]))
                fwd, left = (traj[:, 1], -traj[:, 0])
                xy = np.stack([pose[0] + c * fwd - s * left, pose[1] + s * fwd + c * left], 1)
                plan = {
                    "k": k,
                    "t": np.concatenate([[t], t + 0.5 * np.arange(1, len(traj) + 1)]),
                    "xy": np.vstack([[pose[0], pose[1]], xy]),
                }
                n_plan += 1
                B = (
                    trk["boxes_3d"].tensor.detach().float().cpu().numpy()
                    if len(trk["boxes_3d"].tensor)
                    else np.zeros((0, 9))
                )
                S = trk["scores_3d"].detach().float().cpu().numpy()
                Lb = trk["labels_3d"].detach().cpu().numpy()
                I = trk["track_ids"].detach().cpu().numpy()
                veh = [
                    [
                        round(float(B[i, 0]), 2),
                        round(float(B[i, 1]), 2),
                        round(float(S[i]), 3),
                        int(Lb[i]),
                        int(I[i]),
                    ]
                    for i in range(len(B))
                    if int(Lb[i]) in VEH
                ]
                rec.update(
                    {
                        "kind": "plan",
                        "traj": np.round(traj, 3).tolist(),
                        "infer_s": round(time.time() - ti, 2),
                        "n_trk": int(len(B)),
                        "veh": veh,
                        "cmd": int(info["command"]),
                        "cb_acc": cb_acc,
                        "cb_v": cb_v,
                        "steer": float(info.get("ego_steer", 0.0)),
                        "probes": pr,
                        "cb_dp": cb_dp,
                        "d_act": None if d_act is None else [float(z) for z in d_act],
                        "s_use": s_use,
                        "unit": [float(z) for z in unit],
                        "cos_h": cos_h,
                        "dbev0": dbev0,
                        "a_act": a_act,
                        "first": first,
                    }
                )
                if info.get("obj_boxes"):
                    ob = info["obj_boxes"][0]
                    dx, dy = (float(ob[0]) - pose[0], float(ob[1]) - pose[1])
                    lf, ll = (c * dx + s * dy, -s * dx + c * dy)
                    rec["lead_xy"] = [round(-ll, 2), round(lf, 2)]
                    if veh:
                        d = [math.hypot(b[0] + ll, b[1] - lf) for b in veh]
                        j = int(np.argmin(d))
                        rec["lead_trk"] = {
                            "dist": round(d[j], 2),
                            "score": veh[j][2],
                            "label": veh[j][3],
                        }
            out = waypoints(plan, pose, t)
            if a.gov in ("rgi", "rgb"):
                out, capped = cap_waypoints(out, a.venv)
                rec["capped"] = bool(capped)
            off = next((o for s_, d_, o in win if s_ <= t < s_ + d_), 0.0)
            out = np.array(out, float)
            out[:, 0] += off
            rec["off"] = off
            rec["rec"] = rec["kind"] == "plan"
            rec["wp"] = np.round(out, 3).tolist()
            log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log.flush()
            with open(plan_pipe, "wb") as pipe:
                pipe.write(pickle.dumps(out))
            if rec["kind"] == "plan":
                print(
                    f"step {k} t {t:.1f} v {v:.2f} speed input {v_read:.2f} plan#{n_plan} {rec['infer_s']} s tracks {rec['n_trk']} vehicles {len(rec['veh'])} lead {rec.get('lead_trk')}",
                    flush=True,
                )
            k += 1
        except Exception:
            traceback.print_exc()
            sys.stdout.flush()
            with open(plan_pipe, "wb") as pipe:
                pipe.write(pickle.dumps(None))
            break
    log.close()


if __name__ == "__main__":
    main()
