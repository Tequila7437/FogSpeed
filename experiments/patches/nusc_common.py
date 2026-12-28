import numpy as np
from pyquaternion import Quaternion
from scipy.spatial.transform import Rotation, Slerp
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
EXCLUDE_KW = ("rain", "night", "wet", "dark")
DATAROOT = str(_ROOT / "data/nuscenes")


def filtered_clear_scenes(nusc):
    return [s for s in nusc.scene if not any((k in s["description"].lower() for k in EXCLUDE_KW))]


def ego_traj_interp(nusc, scene, t_targets_us):
    sd_token = nusc.get("sample", scene["first_sample_token"])["data"]["CAM_FRONT"]
    ts, xyz, quats = ([], [], [])
    while sd_token:
        sd = nusc.get("sample_data", sd_token)
        ep = nusc.get("ego_pose", sd["ego_pose_token"])
        ts.append(ep["timestamp"])
        xyz.append(ep["translation"])
        quats.append(Quaternion(ep["rotation"]))
        sd_token = sd["next"]
    ts = np.array(ts, dtype=np.int64)
    xyz = np.array(xyz)
    order = np.argsort(ts)
    ts, xyz = (ts[order], xyz[order])
    quats = [quats[i] for i in order]
    t_targets_us = np.asarray(t_targets_us)
    assert ts[0] - 200000 <= t_targets_us.min() and t_targets_us.max() <= ts[-1] + 200000, (
        f"Requested time range [{t_targets_us.min()}, {t_targets_us.max()}] exceeds the available range [{ts[0]}, {ts[-1]}]"
    )
    t_targets_us = np.clip(t_targets_us, ts[0], ts[-1])
    pos = np.stack([np.interp(t_targets_us, ts, xyz[:, i]) for i in range(3)], axis=-1)
    rots = Rotation.from_quat([[q.x, q.y, q.z, q.w] for q in quats])
    slerp = Slerp(ts.astype(np.float64), rots)
    rot = slerp(t_targets_us.astype(np.float64))
    return (pos, rot)
