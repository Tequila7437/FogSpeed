"""Run one frozen policy through HUGSIM's local observation and plan pipes."""

import argparse
import json
from pathlib import Path
import pickle
import time
import traceback

import cv2
import numpy as np
import torch

from ltf_client import status_feature, waypoints
from nav_models import build, camera_feature, predict


def rollouts(out, model, policy):
    plan = None
    k = 0
    with (out / "client_log.jsonl").open("w", buffering=1) as log:
        while True:
            with (out / "obs_pipe").open("rb") as f:
                packet = pickle.loads(f.read())
            if isinstance(packet, str) and packet == "Done":
                print("Complete", k, flush=True)
                return
            try:
                obs, info = packet
                t = float(info["timestamp"])
                x, y, yaw = (float(info["ego_box"][i]) for i in (0, 1, 6))
                rec = dict(k=k, t=t, v=float(info["ego_velo"]), kind="hold")
                if k % 5 == 0:
                    tick = time.perf_counter()
                    cam = camera_feature(obs["rgb"], policy)
                    st = status_feature(info)
                    tr = predict(model, policy, cam, st, "cuda")
                    if k == 0:
                        print(
                            policy,
                            {name: obs["rgb"][name].shape for name in obs["rgb"]},
                            list(cam.shape),
                            (float(cam.min()), float(cam.max())),
                            st.tolist(),
                            tr[-1].tolist(),
                            flush=True,
                        )
                    c, s = np.cos(yaw), np.sin(yaw)
                    xy = np.stack([x + c * tr[:, 0] - s * tr[:, 1], y + s * tr[:, 0] + c * tr[:, 1]], 1)
                    plan = dict(
                        t=np.concatenate([[t], t + 0.5 * np.arange(1, 9)]), xy=np.vstack([[x, y], xy])
                    )
                    rec.update(
                        kind="plan",
                        traj8=tr.tolist(),
                        cb_v=float(np.hypot(*st[4:6])),
                        cb_acc=float(st[6]),
                        steer=float(info["ego_steer"]),
                        acceleration=float(info["accelerate"]),
                        infer_s=time.perf_counter() - tick,
                    )
                wp = waypoints(plan, (x, y, yaw), t)
                assert wp.shape == (6, 2) and np.isfinite(wp).all()
                rec["wp"] = wp.tolist()
                log.write(json.dumps(rec, allow_nan=False) + "\n")
                with (out / "plan_pipe").open("wb") as f:
                    f.write(pickle.dumps(wp))
                k += 1
            except Exception:
                traceback.print_exc()
                with (out / "plan_pipe").open("wb") as f:
                    f.write(pickle.dumps(None))
                raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=("drivor",), required=True)
    parser.add_argument("--navsim", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model, _ = build(args.policy, args.navsim, args.weights, "cuda")
    rollouts(args.output, model, args.policy)


if __name__ == "__main__":
    main()
