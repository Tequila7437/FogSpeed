import argparse
import dataclasses
import json
import os
import pickle
import re
import sys
import time
import traceback
import types
import numpy as np

CAMS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")
DT = 0.1
MIRROR_OUT = np.array([1.0, -1.0, -1.0], np.float32)
MIRROR_ST = np.array([1, 1, 1, 1, 1, -1, 1, -1], np.float32)


def install_stubs(navsim_root):

    class _AnyMeta(type):
        def __getattr__(cls, name):
            if name.startswith("__"):
                raise AttributeError(name)
            v = type.__call__(cls, name)
            type.__setattr__(cls, name, v)
            return v

    class SemanticMapLayer(metaclass=_AnyMeta):
        def __init__(self, n):
            self.name = n

        def __repr__(self):
            return f"SemanticMapLayer.{self.name}"

    class TrackedObjectType(metaclass=_AnyMeta):
        def __init__(self, n):
            self.name = n

        def __repr__(self):
            return f"TrackedObjectType.{self.name}"

    @dataclasses.dataclass(frozen=True)
    class TrajectorySampling:
        time_horizon: float = 4.0
        interval_length: float = 0.5

        @property
        def num_poses(self):
            return int(self.time_horizon / self.interval_length)

    def mod(name, **kw):
        m = types.ModuleType(name)
        m.__dict__.update(kw)
        sys.modules[name] = m
        return m

    for n in (
        "nuplan",
        "nuplan.common",
        "nuplan.common.maps",
        "nuplan.common.actor_state",
        "nuplan.planning",
        "nuplan.planning.simulation",
        "nuplan.planning.simulation.trajectory",
    ):
        mod(n).__path__ = []
    mod("nuplan.common.maps.abstract_map", SemanticMapLayer=SemanticMapLayer)
    mod("nuplan.common.actor_state.tracked_objects_types", TrackedObjectType=TrackedObjectType)
    mod(
        "nuplan.planning.simulation.trajectory.trajectory_sampling",
        TrajectorySampling=TrajectorySampling,
    )
    src = open(
        os.path.join(navsim_root, "navsim/agents/transfuser/transfuser_features.py"), encoding="utf-8"
    ).read()
    m = re.search("^class BoundingBox2DIndex\\(IntEnum\\):.*?(?=^class |\\Z)", src, re.S | re.M)
    ns = {}
    exec("from enum import IntEnum\n" + m.group(0), ns)
    mod("navsim.agents.transfuser.transfuser_features", BoundingBox2DIndex=ns["BoundingBox2DIndex"])
    sys.path.insert(0, navsim_root)


def camera_feature(obs):
    import cv2

    im = {c: cv2.resize(np.ascontiguousarray(obs["rgb"][c]), (1920, 1080)) for c in CAMS}
    l0 = im["CAM_FRONT_LEFT"][28:-28, 416:-416]
    f0 = im["CAM_FRONT"][28:-28]
    r0 = im["CAM_FRONT_RIGHT"][28:-28, 416:-416]
    st = cv2.resize(np.concatenate([l0, f0, r0], axis=1), (1024, 256))
    return st.astype(np.float32).transpose(2, 0, 1) / 255.0


def status_feature(info, v=None, ax=None):
    yaw = -float(info["ego_steer"])
    fv = float(info["ego_velo"]) if v is None else float(v)
    fa = float(info.get("accelerate", 0.0)) if ax is None else float(ax)
    return np.array(
        [0, 1, 0, 0, fv * np.cos(yaw), fv * np.sin(yaw), fa * np.cos(yaw), fa * np.sin(yaw)], np.float32
    )


def waypoints(plan, pose, t):
    tq = t + 0.5 * np.arange(1, 7)
    T, XY = (plan["t"], plan["xy"])
    xw = np.interp(tq, T, XY[:, 0])
    yw = np.interp(tq, T, XY[:, 1])
    c, s = (np.cos(pose[2]), np.sin(pose[2]))
    dx, dy = (xw - pose[0], yw - pose[1])
    return np.stack([-(-s * dx + c * dy), c * dx + s * dy], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--navsim", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--replan-every", type=int, default=5)
    ap.add_argument("--probes", default="")
    ap.add_argument("--drive", default="none", choices=["none", "vaclamp"])
    ap.add_argument("--clamp-v", type=float, default=10.0)
    ap.add_argument("--sym", type=int, default=0, choices=[0, 1])
    a = ap.parse_args()
    probes = [q for q in a.probes.split(",") if q]
    import torch

    install_stubs(a.navsim)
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
        f"Model loaded in {time.time() - t0:.0f} s | {sum((p.numel() for p in model.parameters()))} parameters, {len(missing)} missing keys, {len(unexpected)} unexpected keys | examples {list(missing)[:4]} {list(unexpected)[:4]}",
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

    obs_pipe = os.path.join(a.output, "obs_pipe")
    plan_pipe = os.path.join(a.output, "plan_pipe")
    log = open(os.path.join(a.output, "client_log.jsonl"), "w")
    plan = None
    k = 0
    n_plan = 0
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
            rec = {"k": k, "t": t, "v": v, "kind": "hold"}
            if plan is None or k - plan["k"] >= a.replan_every:
                ti = time.time()
                cam = camera_feature(obs)
                pr = {}
                for q in probes:
                    if q.startswith("ax"):
                        st = status_feature(info, ax=float(q[2:]))
                    elif q.startswith("v"):
                        st = status_feature(info, v=v * float(q[1:]))
                    else:
                        raise RuntimeError(f"Unknown probe {q}")
                    tr = forward(cam, st)
                    pr[q] = np.round(np.stack([-tr[:6, 1], tr[:6, 0]], 1), 3).tolist()
                st = (
                    status_feature(info, v=a.clamp_v, ax=0.0)
                    if a.drive == "vaclamp"
                    else status_feature(info)
                )
                tr = forward(cam, st)
                if a.sym:
                    if not np.array_equal(st[:4], np.array([0, 1, 0, 0], np.float32)):
                        raise RuntimeError(f"Mirror averaging requires a straight route command, got {st[:4]}")
                    tr_raw = tr
                    tr_mb = forward(np.ascontiguousarray(cam[:, :, ::-1]), st * MIRROR_ST) * MIRROR_OUT
                    tr = 0.5 * (tr_raw + tr_mb)
                c, s = (np.cos(pose[2]), np.sin(pose[2]))
                xy = np.stack(
                    [pose[0] + c * tr[:, 0] - s * tr[:, 1], pose[1] + s * tr[:, 0] + c * tr[:, 1]], 1
                )
                plan = {
                    "k": k,
                    "t": np.concatenate([[t], t + 0.5 * np.arange(1, len(tr) + 1)]),
                    "xy": np.vstack([[pose[0], pose[1]], xy]),
                }
                n_plan += 1
                rec.update(
                    {
                        "kind": "plan",
                        "traj": np.round(np.stack([-tr[:6, 1], tr[:6, 0]], 1), 3).tolist(),
                        "traj8": np.round(tr, 3).tolist(),
                        "infer_s": round(time.time() - ti, 3),
                        "cb_v": float(np.hypot(st[4], st[5])),
                        "cb_acc": float(st[6]),
                        "acc_true": float(info.get("accelerate", 0.0)),
                        "steer": float(info["ego_steer"]),
                        "probes": pr,
                        "drive": a.drive,
                    }
                )
                if a.sym:
                    rec.update(
                        {
                            "sym": 1,
                            "traj8_raw": np.round(tr_raw, 3).tolist(),
                            "traj8_mb": np.round(tr_mb, 3).tolist(),
                        }
                    )
            out = waypoints(plan, pose, t)
            rec["wp"] = np.round(out, 3).tolist()
            log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log.flush()
            with open(plan_pipe, "wb") as pipe:
                pipe.write(pickle.dumps(out))
            if rec["kind"] == "plan" and n_plan % 4 == 1:
                print(
                    f"step {k} t {t:.1f} v {v:.2f} plan#{n_plan} forward displacement at 3 s = {rec['traj'][5][1]:.2f} m",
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
