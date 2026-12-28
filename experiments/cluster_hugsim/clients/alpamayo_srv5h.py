import argparse
import json
import os
import pickle
import sys
import time
import traceback
from collections import deque
import numpy as np

CAMS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")
DT = 0.1
NH = 16
NF = 4


def history(poses, t, v_first):
    T = np.array([p[0] for p in poses])
    X = np.array([p[1] for p in poses])
    Y = np.array([p[2] for p in poses])
    Yw = np.unwrap(np.array([p[3] for p in poses]))
    tq = t + np.arange(-(NH - 1), 1) * DT
    xs, ys, yaws = (np.interp(tq, T, X), np.interp(tq, T, Y), np.interp(tq, T, Yw))
    pre = tq < T[0]
    if pre.any():
        dtb = tq[pre] - T[0]
        xs[pre] = X[0] + v_first * np.cos(Yw[0]) * dtb
        ys[pre] = Y[0] + v_first * np.sin(Yw[0]) * dtb
        yaws[pre] = Yw[0]
    x0, y0, yaw0 = (xs[-1], ys[-1], yaws[-1])
    c, s = (np.cos(yaw0), np.sin(yaw0))
    dx, dy = (xs - x0, ys - y0)
    xyz = np.stack([c * dx + s * dy, -s * dx + c * dy, np.zeros(NH)], 1)
    rel = yaws - yaw0
    R = np.zeros((NH, 3, 3))
    R[:, 0, 0] = np.cos(rel)
    R[:, 0, 1] = -np.sin(rel)
    R[:, 1, 0] = np.sin(rel)
    R[:, 1, 1] = np.cos(rel)
    R[:, 2, 2] = 1.0
    return (xyz, R)


def waypoints(plan, pose, t):
    tq = t + 0.5 * np.arange(1, 7)
    xw = np.interp(tq, plan["t"], plan["xy"][:, 0])
    yw = np.interp(tq, plan["t"], plan["xy"][:, 1])
    c, s = (np.cos(pose[2]), np.sin(pose[2]))
    dx, dy = (xw - pose[0], yw - pose[1])
    fwd = c * dx + s * dy
    left = -s * dx + c * dy
    return np.stack([-left, fwd], 1)


def history_retimed(poses, v_cmd):
    X = np.array([p[1] for p in poses])
    Y = np.array([p[2] for p in poses])
    Yw = np.unwrap(np.array([p[3] for p in poses]))
    seg = np.hypot(np.diff(X), np.diff(Y))
    back = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])
    d = max(v_cmd, 0.0) * DT * np.arange(NH - 1, -1, -1)
    order = np.argsort(back)
    bs, xs_, ys_, yw_ = (back[order], X[order], Y[order], Yw[order])
    xs, ys, yaws = (np.interp(d, bs, xs_), np.interp(d, bs, ys_), np.interp(d, bs, yw_))
    far = d > bs[-1]
    if far.any():
        ext = d[far] - bs[-1]
        xs[far] = xs_[-1] - ext * np.cos(yw_[-1])
        ys[far] = ys_[-1] - ext * np.sin(yw_[-1])
        yaws[far] = yw_[-1]
    x0, y0, yaw0 = (X[-1], Y[-1], Yw[-1])
    c, s = (np.cos(yaw0), np.sin(yaw0))
    dx, dy = (xs - x0, ys - y0)
    xyz = np.stack([c * dx + s * dy, -s * dx + c * dy, np.zeros(NH)], 1)
    rel = yaws - yaw0
    R = np.zeros((NH, 3, 3))
    R[:, 0, 0] = np.cos(rel)
    R[:, 0, 1] = -np.sin(rel)
    R[:, 1, 0] = np.sin(rel)
    R[:, 1, 1] = np.cos(rel)
    R[:, 2, 2] = 1.0
    return (xyz, R)


def history_straight(hx):
    seg = np.hypot(np.diff(hx[:, 0]), np.diff(hx[:, 1]))
    back = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])
    return (np.stack([-back, np.zeros(NH), np.zeros(NH)], 1), np.tile(np.eye(3), (NH, 1, 1)))


def serve(req, model, processor, helper, torch, cam_idx, a):
    out_dir = req["out"]
    seed = int(req.get("seed", 42))
    nav = req.get("nav", "") or None
    k_avg = max(int(req.get("k_avg", 1)), 1)
    hist_clamp = int(req.get("hist_clamp", 0))
    dump_dir = req.get("dump_dir", "")
    dump_first = int(req.get("dump_first", 0))
    replan_every = int(req.get("replan_every", 5))
    sched_a = int(req.get("sched_a", -1))
    sched_b = int(req.get("sched_b", 5))
    seed_list = [int(q) for q in req.get("seed_list") or []]
    obs_pipe = os.path.join(out_dir, "obs_pipe")
    plan_pipe = os.path.join(out_dir, "plan_pipe")
    log = open(os.path.join(out_dir, "client_log.jsonl"), "w")
    frames = {c: deque(maxlen=NF) for c in CAMS}
    poses = []
    plan = None
    k = 0
    n_plan = 0
    v_first = None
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
            if v_first is None:
                v_first = v
            if poses and abs(t - poses[-1][0] - DT) > 0.001:
                raise RuntimeError(f"Expected a {DT} s simulation step, got timestamps {poses[-1][0]} and {t}")
            poses.append((t, *pose))
            for c in CAMS:
                frames[c].append(np.ascontiguousarray(obs["rgb"][c]))
            if len(frames[CAMS[0]]) < NF:
                out = np.stack([np.zeros(6), max(v, 0.0) * 0.5 * np.arange(1, 7)], 1)
                rec = {"k": k, "t": t, "v": v, "kind": "warmup"}
            else:
                rec = {"k": k, "t": t, "v": v, "kind": "hold"}
                if plan is None or k - plan["k"] >= replan_every:
                    x = torch.stack(
                        [torch.from_numpy(np.stack(list(frames[c]))).permute(0, 3, 1, 2) for c in CAMS]
                    )
                    hx, hR = history(poses, t, v_first)
                    if hist_clamp == 1:
                        hx = np.stack(
                            [max(v, 0.0) * DT * np.arange(-(NH - 1), 1), np.zeros(NH), np.zeros(NH)], 1
                        )
                        hR = np.tile(np.eye(3), (NH, 1, 1))
                    elif hist_clamp == 2:
                        hx, hR = history_retimed(poses, v)
                    elif hist_clamp == 3:
                        hx, hR = history_straight(hx)
                    elif hist_clamp != 0:
                        raise RuntimeError(f"Expected hist_clamp in the range 0–3, got {hist_clamp}")
                    messages = helper.create_message(
                        frames=x.flatten(0, 1), camera_indices=cam_idx, nav_text=nav
                    )
                    inputs = processor.apply_chat_template(
                        messages,
                        tokenize=True,
                        add_generation_prompt=False,
                        continue_final_message=True,
                        return_dict=True,
                        return_tensors="pt",
                    )
                    mi = helper.to_device(
                        {
                            "tokenized_data": inputs,
                            "ego_history_xyz": torch.from_numpy(hx).float()[None, None],
                            "ego_history_rot": torch.from_numpy(hR).float()[None, None],
                        },
                        "cuda",
                    )
                    if dump_dir and n_plan < dump_first:
                        os.makedirs(dump_dir, exist_ok=True)
                        np.savez_compressed(
                            os.path.join(dump_dir, f"plan_{n_plan:02d}.npz"),
                            x=x.numpy(),
                            hx=hx,
                            hR=hR,
                            t=t,
                            k=k,
                            v=v,
                            pose=np.array(pose),
                            seed=seed + n_plan,
                        )
                    ti = time.time()
                    trs = []
                    cocs = []
                    for j in range(k_avg):
                        sj = (
                            seed_list[min(n_plan, len(seed_list) - 1)]
                            if seed_list and j == 0
                            else 400 + (sched_a + sched_b * n_plan) % 24
                            if sched_a >= 0 and j == 0
                            else seed + n_plan + 100003 * j
                        )
                        torch.manual_seed(sj)
                        torch.cuda.manual_seed_all(sj)
                        if j == 0:
                            seed0 = sj
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            pred_xyz, _, extra = model.sample_trajectories_from_data_with_vlm_rollout(
                                data=mi,
                                top_p=a.top_p,
                                temperature=a.temperature,
                                num_traj_samples=1,
                                max_generation_length=a.max_gen,
                                return_extra=True,
                            )
                        trs.append(pred_xyz.float().cpu().numpy()[0, 0, 0, :, :2])
                        cocs.append(str(np.asarray(extra["cot"]).flatten()[0]))
                    traj = np.mean(np.stack(trs), 0) if len(trs) > 1 else trs[0]
                    coc = cocs[0]
                    c, s = (np.cos(pose[2]), np.sin(pose[2]))

                    def _ap(tr):
                        P = np.vstack([[0.0, 0.0], tr[:15]])
                        return float(
                            2 * (np.linalg.norm(np.diff(P, axis=0), axis=1).sum() - 1.5 * v) / 2.25
                        )

                    xy = np.stack(
                        [
                            pose[0] + c * traj[:, 0] - s * traj[:, 1],
                            pose[1] + s * traj[:, 0] + c * traj[:, 1],
                        ],
                        1,
                    )
                    plan = {
                        "k": k,
                        "t": np.concatenate([[t], t + DT * np.arange(1, 65)]),
                        "xy": np.vstack([[pose[0], pose[1]], xy]),
                    }
                    n_plan += 1
                    rec["seed"] = int(seed0)
                    h32 = np.asarray(hx, np.float32)
                    hb = (
                        np.rint(
                            (np.diff(h32[:, 0]) + np.float32(4.0)) / np.float32(8.0) * np.float32(999.0)
                        )
                        .astype(int)
                        .tolist()
                    )
                    rec.update(
                        {
                            "kind": "plan",
                            "coc": coc,
                            "traj": np.round(traj, 3).tolist(),
                            "infer_s": round(time.time() - ti, 2),
                            "hist_speed": round(float(np.hypot(*hx[-1, :2] - hx[-2, :2]) / DT), 2),
                            "hist_bins": hb,
                        }
                    )
                    if hist_clamp >= 2:
                        rec.update({"hist_mode": hist_clamp, "hx": np.round(hx, 3).tolist()})
                    rec.update(
                        {
                            "k_avg": len(trs),
                            "ap_k": [round(_ap(tr), 4) for tr in trs],
                            "ap_mean": round(_ap(traj), 4),
                            "coc_k": cocs,
                            "traj_k": [np.round(tr, 3).tolist() for tr in trs],
                        }
                    )
                out = waypoints(plan, pose, t)
            rec["wp"] = np.round(out, 3).tolist()
            log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log.flush()
            with open(plan_pipe, "wb") as pipe:
                pipe.write(pickle.dumps(out))
            if rec["kind"] == "plan":
                print(
                    f"step {k} t {t:.1f} v {v:.3f} plan#{n_plan} {rec['infer_s']}s ap {rec['ap_mean']:+.2f} | {rec['coc'][:70]}",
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--srv-dir", required=True)
    ap.add_argument("--ckpt", default="nvidia/Alpamayo-1.5-10B")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.98)
    ap.add_argument("--max-gen", type=int, default=256)
    a = ap.parse_args()
    os.makedirs(a.srv_dir, exist_ok=True)
    ctl = os.path.join(a.srv_dir, "ctl")
    for f in ("ready", "pid"):
        if os.path.exists(os.path.join(a.srv_dir, f)):
            os.remove(os.path.join(a.srv_dir, f))
    if os.path.exists(ctl):
        os.remove(ctl)
    os.mkfifo(ctl)
    import torch
    from alpamayo1_5 import helper
    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5

    t0 = time.time()
    model = Alpamayo1_5.from_pretrained(
        a.ckpt, dtype=torch.bfloat16, attn_implementation="flash_attention_2"
    ).to("cuda")
    model.eval()
    processor = helper.get_processor(model.tokenizer)
    cam_idx = torch.tensor([0, 1, 2], dtype=torch.int64)
    print(f"model loaded in {time.time() - t0:.0f}s", flush=True)
    open(os.path.join(a.srv_dir, "pid"), "w").write(str(os.getpid()))
    open(os.path.join(a.srv_dir, "ready"), "w").write("ok")
    n = 0
    while True:
        with open(ctl, "r") as f:
            line = f.readline().strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            print("Cannot parse request:", line[:200], flush=True)
            continue
        if req.get("cmd") == "quit":
            print(f"quit after {n} runs", flush=True)
            break
        t1 = time.time()
        print(
            f"== run {n + 1}: {req.get('out')} seed {req.get('seed')} sched_a {req.get('sched_a', -1)} sched_b {req.get('sched_b', 5)} k_avg {req.get('k_avg', 1)} clamp {req.get('hist_clamp', 0)}",
            flush=True,
        )
        try:
            serve(req, model, processor, helper, torch, cam_idx, a)
        except Exception:
            traceback.print_exc()
            sys.stdout.flush()
        try:
            open(os.path.join(req["out"], "srv_done"), "w").write("ok")
        except Exception:
            traceback.print_exc()
        n += 1
        print(f"== run {n} served in {time.time() - t1:.0f}s", flush=True)


if __name__ == "__main__":
    main()
