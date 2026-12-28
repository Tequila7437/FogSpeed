import argparse
import io
import json
import os
import pickle
import sys
import time
import traceback
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ltf_client as LC


def jpeg_rt(img):
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG")
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB")).copy()


def schedule(seed, t_max=12.0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(int(rng.integers(1, 4))):
        for _try in range(20):
            s = float(rng.uniform(1.0, t_max - 2.0))
            d = float(rng.uniform(1.0, 2.0))
            o = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.5))
            if all((s + d + 0.5 < a or s > a + b + 0.5 for a, b, _ in out)):
                out.append((s, d, o))
                break
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--navsim", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--replan-every", type=int, default=5)
    ap.add_argument("--rec-every", type=int, default=2)
    ap.add_argument("--perturb", type=int, default=0, choices=[0, 1])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import torch

    LC.install_stubs(a.navsim)
    from navsim.agents.transfuser.transfuser_config import TransfuserConfig
    from navsim.agents.transfuser.transfuser_model import TransfuserModel

    cfg = TransfuserConfig()
    cfg.latent = True
    t0 = time.time()
    model = TransfuserModel(cfg)
    sd = torch.load(a.state, map_location="cpu", weights_only=True)
    key = "_transfuser_model."
    sd = {k[k.index(key) + len(key) :]: v for k, v in sd.items() if key in k}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(
        f"Model loaded in {time.time() - t0:.0f} s | {len(missing)} missing keys, {len(unexpected)} unexpected keys",
        flush=True,
    )
    if missing or unexpected:
        raise SystemExit("Checkpoint keys do not match the model")
    model = model.cuda().eval()
    lidar = torch.zeros(1, 1, 256, 256).cuda()

    def forward(cam, st):
        with torch.no_grad():
            o = model(
                {
                    "camera_feature": torch.from_numpy(cam)[None].cuda(),
                    "lidar_feature": lidar,
                    "status_feature": torch.from_numpy(st)[None].cuda(),
                }
            )
        return o["trajectory"][0].float().cpu().numpy()

    win = schedule(a.seed) if a.perturb else []
    print(f"Perturbation window {win}", flush=True)
    rec = os.path.join(a.output, "rec")
    os.makedirs(rec, exist_ok=True)
    obs_pipe = os.path.join(a.output, "obs_pipe")
    plan_pipe = os.path.join(a.output, "plan_pipe")
    log = open(os.path.join(a.output, "client_log.jsonl"), "w")
    plan = None
    k = 0
    n_rec = 0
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
            cam = LC.camera_feature({"rgb": {c: jpeg_rt(obs["rgb"][c]) for c in LC.CAMS}})
            st = LC.status_feature(info)
            tr = forward(cam, st)
            kind = "hold"
            if plan is None or k - plan["k"] >= a.replan_every:
                c_, s_ = (np.cos(pose[2]), np.sin(pose[2]))
                xy = np.stack(
                    [pose[0] + c_ * tr[:, 0] - s_ * tr[:, 1], pose[1] + s_ * tr[:, 0] + c_ * tr[:, 1]], 1
                )
                plan = {
                    "k": k,
                    "t": np.concatenate([[t], t + 0.5 * np.arange(1, len(tr) + 1)]),
                    "xy": np.vstack([[pose[0], pose[1]], xy]),
                }
                kind = "plan"
            out = LC.waypoints(plan, pose, t)
            off = next((o for s, d, o in win if s <= t < s + d), 0.0)
            out = out.copy()
            out[:, 0] += off
            r = k % a.rec_every == 0
            if r:
                sem = [obs["semantic"].get(c) for c in LC.CAMS]
                np.savez_compressed(
                    os.path.join(rec, f"{k:04d}.npz"),
                    rgb=np.stack([obs["rgb"][c] for c in LC.CAMS]),
                    depth=np.stack([obs["depth"][c] for c in LC.CAMS]).astype(np.float16),
                    sem=np.stack(
                        [
                            s if s is not None else np.zeros(obs["rgb"][c].shape[:2], np.uint8)
                            for s, c in zip(sem, LC.CAMS)
                        ]
                    ).astype(np.uint8),
                    has_sem=np.array([s is not None for s in sem]),
                    st=st,
                    tr=tr.astype(np.float32),
                    k=k,
                    t=t,
                    v=v,
                    steer=float(info["ego_steer"]),
                    pose=np.array(pose),
                    off=off,
                )
                n_rec += 1
            log.write(json.dumps({"k": k, "t": t, "v": v, "kind": kind, "off": off, "rec": r}) + "\n")
            log.flush()
            with open(plan_pipe, "wb") as pipe:
                pipe.write(pickle.dumps(out))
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
