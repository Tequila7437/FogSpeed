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
    ap.add_argument("--gov", default="none", choices=["none", "rg", "rgbL", "rgbG", "rgbV"])
    ap.add_argument("--veto-thr", type=float, default=0.5)
    ap.add_argument("--venv", type=float, default=0.0)
    ap.add_argument("--gate-hw", type=float, default=1.75)
    ap.add_argument("--gate-r", type=float, default=40.0)
    ap.add_argument("--gate-s", type=float, default=0.3)
    ap.add_argument("--gate-m", type=int, default=1)
    ap.add_argument("--gate-n", type=int, default=1)
    ap.add_argument("--gate-hold", type=float, default=2.0)
    ap.add_argument("--v-latch", type=float, default=0.5)
    ap.add_argument("--law", default="g4", choices=["g4", "g8"])
    ap.add_argument("--a-env", type=float, default=3.0)
    ap.add_argument("--lead", type=float, default=0.0)
    ap.add_argument("--bias", type=float, default=0.0)
    ap.add_argument("--v-rel", type=float, default=0.0)
    a = ap.parse_args()
    if a.gov != "none" and a.venv <= 0:
        raise SystemExit("Set --venv whenever --gov is active")
    if a.law == "g8" and a.gov != "rgbV":
        raise SystemExit("Use --law g8 with --gov rgbV")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from p01_ops import cap_waypoints
    import g8_law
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
    print(
        f"Speed control {a.gov} | cap={a.venv} half-width={a.gate_hw} range={a.gate_r} score={a.gate_s} votes={a.gate_m}/{a.gate_n} hold={a.gate_hold} latch speed={a.v_latch}",
        flush=True,
    )
    Q0 = "Can you see a vehicle ahead in our lane? Answer yes or no."
    Q2 = "Is there a parked vehicle at the side of the road ahead? Answer yes or no."
    QCAMS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")
    srv = os.environ.get("ALP_SRV", "") if a.gov == "rgbV" else ""
    QNPZ = os.path.join(srv or a.output, "q.npz")
    if a.gov == "rgbV" and (not (srv and os.path.exists(os.path.join(srv, "ready")))):
        raise SystemExit("Start the observer at ALP_SRV before using rgbV")
    print(
        f"Observer {srv or 'none'} | veto threshold={a.veto_thr} questions={([Q0, Q2] if srv else [])}",
        flush=True,
    )

    def ask(obs, k):
        npz = QNPZ
        np.savez(npz, **{c: np.ascontiguousarray(obs["rgb"][c]) for c in QCAMS})
        with open(os.path.join(srv, "req"), "w") as f:
            f.write(json.dumps({"npz": npz, "questions": [Q0, Q2], "k": k}) + "\n")
        with open(os.path.join(srv, "resp"), "r") as f:
            r = json.loads(f.readline())
        if r.get("err") or r.get("k") != k or len(r.get("q", [])) != 2:
            raise RuntimeError(f"Unexpected observer response: {r}")
        return r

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
    shadow = a.gov in ("rgbL", "rgbG")
    v_cmd = None
    win = []
    t_seen = None
    brk = False
    latched = False
    st_mem = None
    st_plan = None
    st_fresh = None
    LAW = None
    print(f"Speed control law {a.law} | a_env={a.a_env} lead={a.lead} bias={a.bias} v_rel={a.v_rel}", flush=True)

    def boxes(trk):
        B = (
            trk["boxes_3d"].tensor.detach().float().cpu().numpy()
            if len(trk["boxes_3d"].tensor)
            else np.zeros((0, 9))
        )
        S = trk["scores_3d"].detach().float().cpu().numpy()
        Lb = trk["labels_3d"].detach().cpu().numpy()
        I = trk["track_ids"].detach().cpu().numpy()
        return (
            [
                [
                    round(float(B[i, 0]), 2),
                    round(float(B[i, 1]), 2),
                    round(float(S[i]), 3),
                    int(Lb[i]),
                    int(I[i]),
                ]
                for i in range(len(B))
                if int(Lb[i]) in VEH
            ],
            int(len(B)),
        )

    def lead_rec(info, pose, veh):
        if not info.get("obj_boxes"):
            return (None, None)
        c, s = (np.cos(pose[2]), np.sin(pose[2]))
        ob = info["obj_boxes"][0]
        dx, dy = (float(ob[0]) - pose[0], float(ob[1]) - pose[1])
        lf, ll = (c * dx + s * dy, -s * dx + c * dy)
        lxy = [round(-ll, 2), round(lf, 2)]
        if not veh:
            return (lxy, None)
        d = [math.hypot(b[0] + ll, b[1] - lf) for b in veh]
        j = int(np.argmin(d))
        return (
            lxy,
            {
                "dist": round(d[j], 2),
                "score": veh[j][2],
                "label": veh[j][3],
                "x": veh[j][0],
                "y": veh[j][1],
            },
        )

    while True:
        with open(obs_pipe, "rb") as pipe:
            raw = pickle.loads(pipe.read())
        if isinstance(raw, str) and raw == "Done":
            print("done", flush=True)
            break
        try:
            obs, info = raw
            t = float(info["timestamp"])
            eb = info["ego_box"]
            pose = (float(eb[0]), float(eb[1]), float(eb[6]))
            v = float(info["ego_velo"])
            a_act = float(info.get("accelerate", 0.0))
            if t_prev is not None and abs(t - t_prev - DT) > 0.001:
                raise RuntimeError(f"Expected a {DT} s simulation step, got timestamps {t_prev} and {t}")
            t_prev = t
            rec = {"k": k, "t": t, "v": v, "kind": "hold"}
            call = plan is None or k - plan["k"] >= a.replan_every
            if call and shadow:
                with torch.no_grad():
                    for q in ("scene_token", "timestamp", "prev_bev"):
                        if not hasattr(model, q):
                            setattr(model, q, None)
                    if st_fresh is None:
                        st_fresh = snap(model)
                    restore(model, st_mem if st_mem is not None else st_fresh)
                    dbev0_mem = model.prev_bev is None
                    img, metas, l2g_t, l2g_r, ts, cmd = parse(
                        obs, info, a.rgb_as_is, LiDARInstance3DBoxes
                    )
                    cb_v_mem = float(metas[0]["can_bus"][13])
                    cb_acc_mem = float(metas[0]["can_bus"][7])
                    trk_m, _ = uniad_forward(
                        model, img, metas, l2g_t, l2g_r, ts, cmd, first=st_mem is None
                    )
                    st_mem = snap(model)
                veh_m, n_m = boxes(trk_m)
                hit = any(
                    (
                        abs(b[0]) <= a.gate_hw and 0 < b[1] <= a.gate_r and (b[2] >= a.gate_s)
                        for b in veh_m
                    )
                )
                if a.gov == "rgbG":
                    win = (win + [hit])[-a.gate_n :]
                    if sum(win) >= a.gate_m:
                        t_seen = t
                lxy_m, ltrk_m = lead_rec(info, pose, veh_m)
                rec.update(
                    {
                        "veh_mem": veh_m,
                        "n_trk_mem": n_m,
                        "hit": hit,
                        "win": list(win),
                        "lead_trk_mem": ltrk_m,
                        "dbev0_mem": dbev0_mem,
                        "cb_v_mem": cb_v_mem,
                        "cb_acc_mem": cb_acc_mem,
                    }
                )
            if a.gov == "rgbV":
                r = ask(obs, k)
                s0, s2 = (r["q"][0][0], r["q"][1][0])
                hit = bool(s0 > 0 and s2 <= a.veto_thr)
                if k == 0:
                    rec["vq_repeat"] = ask(obs, k)["q"]
                    rec["vq_shape"] = r.get("shape")
                if hit:
                    t_seen = t
                rec.update({"vq": r["q"], "hit": hit, "vqa_s": r["s"]})
            if a.gov != "none":
                if a.gov == "rgbG":
                    brk = bool(
                        sum(win) >= a.gate_m or (t_seen is not None and t - t_seen < a.gate_hold - 1e-09)
                    )
                if a.gov == "rgbV":
                    brk = bool(rec["hit"] or (t_seen is not None and t - t_seen < a.gate_hold - 1e-09))
                if a.law == "g8":
                    if LAW is None:
                        LAW = g8_law.G8Law(a.venv, a.a_env, a.lead, a.bias, a.v_rel, a.veto_thr)
                    o = LAW.step(t, v, s0, s2)
                    v_cmd = o["v_cmd"]
                    brk = o["brk"]
                    latched = o["latched"]
                    v_read = o["v_read"]
                    gkw = {"velo": v_read, "acc_x": 0.0}
                    rec["gov"] = [v, v_cmd, brk, latched]
                    rec["g8"] = {"v_read": v_read, "cruise": o["cruise"], "onset": o["onset"]}
                else:
                    if (shadow or a.gov == "rgbV") and k >= 1 and (v < a.v_latch):
                        latched = True
                    tgt = 0.0 if brk or latched else a.venv
                    v_cmd = (
                        v
                        if v_cmd is None
                        else max(tgt, v_cmd - 3.0 * DT)
                        if v_cmd > tgt
                        else min(tgt, v_cmd + 1.0 * DT)
                    )
                    v_read = v_cmd
                    gkw = {"velo": v_read, "acc_x": 0.0}
                    rec["gov"] = [v, v_cmd, brk, latched]
            else:
                v_read = v
                gkw = {}
            if call:
                ti = time.time()
                with torch.no_grad():
                    for q in ("scene_token", "timestamp", "prev_bev"):
                        if not hasattr(model, q):
                            setattr(model, q, None)
                    if shadow:
                        restore(model, st_plan if st_plan is not None else st_fresh)
                    first = n_plan == 0
                    if a.gov in ("rgbL", "rgbG", "rgbV"):
                        model.prev_bev = None
                    dbev0 = model.prev_bev is None
                    img, metas, l2g_t, l2g_r, ts, cmd = parse(
                        obs, info, a.rgb_as_is, LiDARInstance3DBoxes, **gkw
                    )
                    cb_acc = float(metas[0]["can_bus"][7])
                    cb_v = float(metas[0]["can_bus"][13])
                    trk, rp = uniad_forward(model, img, metas, l2g_t, l2g_r, ts, cmd, first=first)
                    cb_dp = [float(z) for z in metas[0]["can_bus"][:3]]
                    if shadow:
                        st_plan = snap(model)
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
                veh, n_b = boxes(trk)
                lxy, ltrk = lead_rec(info, pose, veh)
                rec.update(
                    {
                        "kind": "plan",
                        "traj": np.round(traj, 3).tolist(),
                        "infer_s": round(time.time() - ti, 2),
                        "n_trk": n_b,
                        "veh": veh,
                        "cmd": int(info["command"]),
                        "cb_acc": cb_acc,
                        "cb_v": cb_v,
                        "cb_dp": cb_dp,
                        "dbev0": dbev0,
                        "a_act": a_act,
                        "first": first,
                    }
                )
                if lxy is not None:
                    rec["lead_xy"] = lxy
                if ltrk is not None:
                    rec["lead_trk"] = ltrk
            out = waypoints(plan, pose, t)
            if a.gov in ("rgbL", "rgbG", "rgbV"):
                if latched or v_cmd <= 1e-06:
                    out = np.zeros_like(out)
                    rec["capped"] = True
                elif a.law == "g8":
                    out, capped = cap_waypoints(out, v_cmd)
                    rec["capped"] = bool(capped)
                    rec["cap_v"] = float(v_cmd)
                else:
                    out, capped = cap_waypoints(out, min(a.venv, v_cmd))
                    rec["capped"] = bool(capped)
            rec["wp"] = np.round(out, 3).tolist()
            log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log.flush()
            with open(plan_pipe, "wb") as pipe:
                pipe.write(pickle.dumps(out))
            if rec["kind"] == "plan":
                print(
                    f"step {k} t {t:.1f} v {v:.2f} command {v_read:.2f} brake {brk} latched {latched} plan#{n_plan} {rec['infer_s']} s tracks {rec['n_trk']} memory tracks {rec.get('n_trk_mem')} lead {rec.get('lead_trk')} memory lead {rec.get('lead_trk_mem')}",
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
    if a.gov == "rgbV" and os.path.exists(QNPZ):
        os.remove(QNPZ)


if __name__ == "__main__":
    main()
