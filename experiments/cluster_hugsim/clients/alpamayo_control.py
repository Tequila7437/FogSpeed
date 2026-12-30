import argparse, copy, json, os, pickle, sys, time, traceback, zlib
from collections import deque
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpamayo_gov2_client import CAMS, DT, NF, NH, gov_update, history, history_retimed, waypoints
from p10_ops import gov4_init
from p46_ops import gov6_update
from p01_ops import cap_waypoints, rand_history, progress, TAU
from p20_ops import warm_wp, lead_v, is_cruise

MODES = ("orig", "clamp", "cap", "capclamp", "randh", "gov", "govng", "gov4")
GOV = {"gate": 1, "see_thr": 0.0, "see_n": 1, "hold_s": 2.0, "a_brake": 3.0, "a_rec": 1.0}


def brake_wp(out, v, a):
    out = np.asarray(out, float)
    s = progress(out)
    tb = np.minimum(TAU, max(v, 0.0) / a)
    target = np.minimum(s, max(v, 0.0) * tb - 0.5 * a * tb**2)
    pts = np.vstack([[0.0, 0.0], out])
    seg = np.concatenate([[0.0], s])
    keep = np.concatenate([[True], np.diff(seg) > 1e-09])
    return np.stack(
        [np.interp(target, seg[keep], pts[keep, 0]), np.interp(target, seg[keep], pts[keep, 1])], 1
    )


def flat_history(v):
    return (
        np.stack([max(v, 0.0) * DT * np.arange(-(NH - 1), 1), np.zeros(NH), np.zeros(NH)], 1),
        np.tile(np.eye(3), (NH, 1, 1)),
    )


def pick_history(mode, poses, t, v, v_first, seed, n_plan, rand_p, v_cmd, key=0, hist="straight"):
    if mode == "gov4" and hist == "path":
        hx, hR = history_retimed(poses, v_cmd)
        return (hx, hR, "path")
    if mode in ("gov", "govng", "gov4"):
        hx, hR = flat_history(v_cmd)
        return (hx, hR, True)
    flat = mode in ("clamp", "capclamp") or (mode == "randh" and rand_history(seed, n_plan, rand_p, key))
    if flat:
        hx, hR = flat_history(v)
        return (hx, hR, True)
    hx, hR = history(poses, t, v_first)
    return (hx, hR, False)


def serve(req, model, processor, helper, torch, cam_idx, a, ids):
    out_dir = req["out"]
    mode = req["mode"]
    seed = int(req.get("seed", 42))
    nav = req.get("nav", "") or None
    replan_every = int(req.get("replan_every", 5))
    v_cap = float(req.get("v_cap", 0.0))
    v_env = float(req.get("v_env", 0.0))
    rand_p = float(req.get("rand_p", 0.5))
    questions = [q.strip() for q in req.get("vqa", "").split("||") if q.strip()]
    if mode not in MODES:
        raise SystemExit(f"Unknown control mode {mode}")
    key = zlib.crc32(os.path.basename(os.path.normpath(out_dir)).encode())
    if mode in ("gov", "gov4") and (not questions):
        raise SystemExit("The speed controller requires at least one question in vqa")
    qlog = [q.strip() for q in req.get("vqa_log", "").split("||") if q.strip()]
    log_every = int(req.get("log_every", 2))
    gate_rule = req.get("gate_rule", "single")
    veto_thr = float(req.get("veto_thr", 0.5))
    a_env = float(req.get("a_env", 3.0))
    if not 0.1 <= a_env <= 10.0:
        raise SystemExit(f"Invalid braking deceleration a_env={a_env}")
    hold = int(req.get("hold", 0))
    if hold not in (0, 1):
        raise SystemExit(f"Expected hold=0 or 1, got {hold}")
    ki = float(req.get("ki", 0.0))
    i_max = float(req.get("i_max", 1.0))
    i_int = 0.0
    if not (0.0 <= ki <= 2.0 and 0.0 <= i_max <= 3.0) or (ki > 0 and mode != "gov4"):
        raise SystemExit(f"Invalid integral control settings ki={ki} i_max={i_max} for mode {mode}")
    warm = int(req.get("warm", 0))
    lead = float(req.get("lead", 0.0))
    bias = float(req.get("bias", 0.0))
    v_rel = float(req.get("v_rel", 0.0))
    if not 0.0 <= v_rel <= 5.0:
        raise SystemExit(f"Invalid release speed v_rel={v_rel}")
    lat_k = int(req.get("lat_k", 0))
    ask_every = int(req.get("ask_every", 1))
    ask_front_only = int(req.get("ask_front_only", 0))
    if not 0 <= lat_k <= 50 or not 1 <= ask_every <= 50 or ask_front_only not in (0, 1):
        raise SystemExit(
            f"Invalid observer settings lat_k={lat_k} ask_every={ask_every} ask_front_only={ask_front_only}"
        )
    q_pending = deque()
    q_live = None
    q_live_k = None
    cam_logged = False
    if (
        warm not in (0, 1)
        or not (0.0 <= lead <= 1.5 and 0.0 <= bias <= 1.0)
        or ((warm or lead > 0 or bias > 0) and mode != "gov4")
        or (bias > 0 and ki > 0)
    ):
        raise SystemExit(f"Invalid warm={warm} lead={lead} bias={bias} for mode {mode} with ki={ki}")
    if gate_rule not in ("single", "veto") or (
        gate_rule == "veto" and (mode != "gov4" or len(questions) != 2)
    ):
        raise SystemExit(f"Invalid rule {gate_rule} for mode {mode} with {len(questions)} questions")
    if log_every < 1:
        raise SystemExit("log_every must be at least 1")
    latch = int(req.get("latch", 0))
    hist = req.get("hist", "straight")
    see_thr = float(req.get("see_thr", 0.0))
    see_m = int(req.get("see_m", 1))
    see_n = int(req.get("see_n", 1))
    if hist not in ("straight", "path") or not 1 <= see_m <= see_n:
        raise SystemExit(f"Invalid gov4 settings hist={hist} see_m={see_m} see_n={see_n}")
    yes_ids, no_ids, gc = ids

    def vqa_scores(x, qs=None, ci=None):
        out = []
        for q in questions if qs is None else qs:
            msg = helper.create_vqa_message(
                x.flatten(0, 1), question=q, camera_indices=cam_idx if ci is None else ci
            )
            inp = processor.apply_chat_template(
                msg,
                tokenize=True,
                add_generation_prompt=False,
                continue_final_message=True,
                return_dict=True,
                return_tensors="pt",
            )
            td = dict(helper.to_device({"tokenized_data": inp}, "cuda")["tokenized_data"])
            iid = td.pop("input_ids")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                o = model.vlm.generate(input_ids=iid, **td, generation_config=copy.deepcopy(gc))
            lp = torch.log_softmax(o.logits[0][0].float(), -1)
            ly = torch.logsumexp(lp[yes_ids], 0).item()
            ln = torch.logsumexp(lp[no_ids], 0).item()
            out.append([round(ly - ln, 4), round(float(np.exp(ly) + np.exp(ln)), 4)])
        return out

    def cam_labels(ci):
        m = helper.create_vqa_message(
            torch.zeros(4 * len(ci), 3, 8, 8, dtype=torch.uint8), question="x", camera_indices=ci
        )
        return [
            c["text"]
            for c in m[1]["content"]
            if c.get("type") == "text" and c["text"].endswith("camera: ")
        ]

    direct = int(req["immediate"])
    constant = int(req["fixed"])
    assert direct in (0, 1) and (
        not direct or (mode == "gov4" and ask_front_only == 1 and (ask_every == 5) and (lat_k == 7))
    )
    assert constant in (0, 1) and (not constant or mode == "clamp")
    obs_pipe = os.path.join(out_dir, "obs_pipe")
    plan_pipe = os.path.join(out_dir, "plan_pipe")
    log = open(os.path.join(out_dir, "client_log.jsonl"), "w")
    log.write(
        json.dumps(
            {"k": -1, "kind": "request", **{q: req[q] for q in req if q != "out"}}, ensure_ascii=False
        )
        + "\n"
    )
    log.flush()
    frames = {c: deque(maxlen=NF) for c in CAMS}
    poses = []
    plan = None
    k = 0
    n_plan = 0
    v_first = None
    v_cmd = None
    st = None
    v_hist = None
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
                raise RuntimeError(
                    f"Expected a {DT} s simulation step, got timestamps {poses[-1][0]} and {t}"
                )
            poses.append((t, *pose))
            for c in CAMS:
                frames[c].append(np.ascontiguousarray(obs["rgb"][c]))
            if len(frames[CAMS[0]]) < NF:
                out = np.stack([np.zeros(6), max(v, 0.0) * 0.5 * np.arange(1, 7)], 1)
                rec = {"k": k, "t": t, "v": v, "kind": "warmup"}
                if warm:
                    venv = v_env if v_env > 0 else v_first
                    if st is None:
                        st = gov4_init(v, t, see_n)
                        st["v_cmd"] = lead_v(v, venv, a_env, lead)
                    st, _ = gov6_update(
                        st,
                        t,
                        v,
                        None,
                        venv,
                        GOV["gate"],
                        see_thr,
                        see_m,
                        see_n,
                        GOV["hold_s"],
                        GOV["a_brake"],
                        GOV["a_rec"],
                        latch,
                        a_env,
                        v_rel,
                    )
                    v_cmd = st["v_cmd"]
                    out = warm_wp(v, venv, a_env)
                    rec["gov"] = {
                        "v_env": round(float(venv), 3),
                        "v_cmd": round(float(v_cmd), 3),
                        "brk": st["brk"],
                        "latched": st["latched"],
                        "a_env": a_env,
                        "warm": True,
                    }
            else:
                rec = {"k": k, "t": t, "v": v, "kind": "hold"}
                x = None
                need_plan = plan is None or k - plan["k"] >= replan_every
                cruise_now = False
                if mode in ("gov", "govng", "gov4"):
                    venv = v_env if v_env > 0 else v_first
                    gov = {}
                    score = None
                    if st is None:
                        st = (
                            gov4_init(v, t, see_n)
                            if mode == "gov4"
                            else {
                                "v_cmd": max(v, 0.0),
                                "t_cmd": t,
                                "n_see": 0,
                                "t_seen": None,
                                "brk": False,
                            }
                        )
                        if lead > 0 and mode == "gov4":
                            st["v_cmd"] = lead_v(v, venv, a_env, lead)
                    if mode in ("gov", "gov4"):
                        x = torch.stack(
                            [
                                torch.from_numpy(np.stack(list(frames[c]))).permute(0, 3, 1, 2)
                                for c in CAMS
                            ]
                        )
                        xz = x[:, -1:].expand(-1, x.shape[1], -1, -1, -1).contiguous()
                        if k % ask_every == 0:
                            if ask_front_only:
                                xi = xz[1:2]
                                ci = cam_idx[1:2]
                            else:
                                xi = xz
                                ci = None
                            tq = time.time()
                            vq_new = vqa_scores(xi, ci=ci)
                            gov["vqa_s"] = round(time.time() - tq, 2)
                            gov["ask"] = True
                            if ask_front_only and (not cam_logged):
                                gov["cam"] = cam_labels(ci)
                                cam_logged = True
                            q_pending.append((k + lat_k, k, vq_new))
                        while q_pending and q_pending[0][0] <= k:
                            _, q_live_k, q_live = q_pending.popleft()
                        vq = q_live
                        if vq is None:
                            gov["q"] = None
                            gov["q_age"] = None
                            score = None
                        else:
                            gov["q"] = vq
                            gov["q_age"] = k - q_live_k
                            score = vq[0][0]
                            if gate_rule == "veto":
                                vetoed = vq[1][0] > veto_thr
                                gov["veto"] = bool(vetoed and vq[0][0] > 0)
                                score = min(vq[0][0], 0.0) - 1e-06 if vetoed else vq[0][0]
                    if mode == "gov4":
                        st, onset = gov6_update(
                            st,
                            t,
                            v,
                            score,
                            venv,
                            GOV["gate"],
                            see_thr,
                            see_m,
                            see_n,
                            GOV["hold_s"],
                            GOV["a_brake"],
                            GOV["a_rec"],
                            latch,
                            a_env,
                            v_rel,
                        )
                        v_cmd = st["v_cmd"]
                    else:
                        st, onset = gov_update(
                            st,
                            t,
                            score,
                            venv,
                            GOV["gate"] if mode == "gov" else 0,
                            GOV["see_thr"],
                            GOV["see_n"],
                            GOV["hold_s"],
                            GOV["a_brake"],
                            GOV["a_rec"],
                        )
                        v_cmd = st["v_cmd"]
                    if onset:
                        need_plan = True
                    gov.update(
                        {
                            "v_env": round(float(venv), 3),
                            "v_cmd": round(float(v_cmd), 3),
                            "brk": st["brk"],
                            "n_see": st.get("n_see", sum(st.get("win", []))),
                            "onset": onset,
                        }
                    )
                    rec["gov"] = gov
                    if mode == "gov4":
                        gov["latched"] = st["latched"]
                        gov["a_env"] = a_env
                    v_hist = v_cmd
                    if ki > 0:
                        cruise = not st["brk"] and (not st["latched"]) and (v_cmd == venv)
                        if st["brk"] or st["latched"]:
                            i_int = 0.0
                        elif cruise:
                            i_int = min(i_max, max(0.0, i_int + ki * (venv - v) * DT))
                        v_hist = v_cmd + i_int if cruise else v_cmd
                        gov["I"] = round(float(i_int), 4)
                        gov["v_hist"] = round(float(v_hist), 4)
                        gov["cruise"] = bool(cruise)
                    if bias > 0:
                        cruise_now = is_cruise(st, venv)
                        v_hist = v_cmd + bias if cruise_now else v_cmd
                        gov["v_hist"] = round(float(v_hist), 4)
                        gov["cruise"] = bool(cruise_now)
                if qlog and k % log_every == 0:
                    if x is None:
                        x = torch.stack(
                            [
                                torch.from_numpy(np.stack(list(frames[c]))).permute(0, 3, 1, 2)
                                for c in CAMS
                            ]
                        )
                    xq = x[:, -1:].expand(-1, x.shape[1], -1, -1, -1).contiguous()
                    tq2 = time.time()
                    rec["qlog"] = vqa_scores(xq, qlog)
                    rec["qlog_s"] = round(time.time() - tq2, 2)
                if need_plan:
                    if x is None:
                        x = torch.stack(
                            [
                                torch.from_numpy(np.stack(list(frames[c]))).permute(0, 3, 1, 2)
                                for c in CAMS
                            ]
                        )
                    hx, hR, flat = pick_history(
                        mode,
                        poses,
                        t,
                        10.0 if constant else v,
                        v_first,
                        seed,
                        n_plan,
                        rand_p,
                        v_hist if v_hist is not None else v_cmd,
                        key,
                        hist,
                    )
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
                    torch.manual_seed(seed + n_plan)
                    torch.cuda.manual_seed_all(seed + n_plan)
                    ti = time.time()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pred_xyz, _, extra = model.sample_trajectories_from_data_with_vlm_rollout(
                            data=mi,
                            top_p=a.top_p,
                            temperature=a.temperature,
                            num_traj_samples=1,
                            max_generation_length=a.max_gen,
                            return_extra=True,
                        )
                    traj = pred_xyz.float().cpu().numpy()[0, 0, 0, :, :2]
                    coc = str(np.asarray(extra["cot"]).flatten()[0])
                    c, s = (np.cos(pose[2]), np.sin(pose[2]))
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
                        "biased": bool(bias > 0 and cruise_now),
                    }
                    n_plan += 1
                    rec.update(
                        {
                            "kind": "plan",
                            "coc": coc,
                            "traj": np.round(traj, 3).tolist(),
                            "infer_s": round(time.time() - ti, 2),
                            "hist_speed": round(float(np.hypot(*hx[-1, :2] - hx[-2, :2]) / DT), 2),
                            "flat": flat if flat == "path" else bool(flat),
                        }
                    )
                out = waypoints(plan, pose, t)
                if mode in ("cap", "capclamp"):
                    out, capped = cap_waypoints(out, v_cap)
                    rec["capped"] = bool(capped)
                if ki > 0 and mode == "gov4" and (st is not None) and (i_int > 0):
                    out, capped = cap_waypoints(out, venv)
                    rec["capped"] = bool(capped)
                if bias > 0 and (plan["biased"] or cruise_now):
                    out, capped = cap_waypoints(out, venv)
                    rec["capped"] = bool(capped)
                if direct and st is not None and st["brk"] and (not st["latched"]):
                    rec["initial_wp"] = np.round(out, 3).tolist()
                    out = brake_wp(out, v, GOV["a_brake"])
                    rec["direct"] = True
                if hold and mode == "gov4" and (st is not None) and st["latched"]:
                    out = np.zeros((6, 2))
                    rec["held"] = True
            rec["wp"] = np.round(out, 3).tolist()
            log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log.flush()
            with open(plan_pipe, "wb") as pipe:
                pipe.write(pickle.dumps(out))
            if rec["kind"] == "plan":
                print(
                    f"step {k} t {t:.1f} v {v:.2f} plan#{n_plan} {rec['infer_s']}s | {rec['coc'][:70]}",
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
    tok = model.tokenizer

    def first_id(w):
        q = tok.encode(w, add_special_tokens=False)
        return q[0] if len(q) == 1 else None

    yes_ids = sorted({i for i in map(first_id, ("Yes", "yes", " Yes", " yes", "YES")) if i is not None})
    no_ids = sorted({i for i in map(first_id, ("No", "no", " No", " no", "NO")) if i is not None})
    gc = copy.deepcopy(model.vlm.generation_config)
    gc.do_sample = False
    gc.top_p = None
    gc.top_k = None
    gc.temperature = None
    gc.num_return_sequences = 1
    gc.max_new_tokens = 1
    gc.output_logits = True
    gc.return_dict_in_generate = True
    gc.pad_token_id = tok.pad_token_id
    ids = (yes_ids, no_ids, gc)
    _m1 = helper.create_vqa_message(
        torch.zeros(4, 3, 8, 8, dtype=torch.uint8), question="x", camera_indices=cam_idx[1:2]
    )
    _lab1 = [
        c["text"] for c in _m1[1]["content"] if c.get("type") == "text" and c["text"].endswith("camera: ")
    ]
    _m3 = helper.create_vqa_message(
        torch.zeros(12, 3, 8, 8, dtype=torch.uint8), question="x", camera_indices=cam_idx
    )
    _lab3 = [
        c["text"] for c in _m3[1]["content"] if c.get("type") == "text" and c["text"].endswith("camera: ")
    ]
    if (
        _lab1 != ["Front camera: "]
        or _lab3 != ["Front left camera: ", "Front camera: ", "Front right camera: "]
        or CAMS[1] != "CAM_FRONT"
    ):
        raise SystemExit(
            f"Camera ID mismatch for single and triple views ({_lab1} and {_lab3}) with CAMS={CAMS}"
        )
    print(f"Camera ID check passed for single and triple views ({_lab1} and {_lab3})", flush=True)
    print(
        f"Model loaded in {time.time() - t0:.0f} s | cameras={CAMS} weights={a.ckpt} yes={yes_ids} no={no_ids}",
        flush=True,
    )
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
            f"== run {n + 1}: {req.get('out')} mode {req.get('mode')} seed {req.get('seed')} v_cap {req.get('v_cap')} v_env {req.get('v_env')}",
            flush=True,
        )
        try:
            serve(req, model, processor, helper, torch, cam_idx, a, ids)
        except BaseException as e:
            traceback.print_exc()
            sys.stdout.flush()
            if isinstance(e, KeyboardInterrupt):
                raise
        try:
            open(os.path.join(req["out"], "srv_done"), "w").write("ok")
        except Exception:
            traceback.print_exc()
        n += 1
        print(f"== run {n} served in {time.time() - t1:.0f}s", flush=True)


if __name__ == "__main__":
    main()
