import os
from pathlib import Path
import numpy as np
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parent.parent
PAIRS = ROOT / "data" / "twin_pairs_eval30"
DATAROOT = str(_ROOT / "data/nuscenes")


def build_index(nusc):
    return {os.path.basename(sd["filename"]): sd["token"] for sd in nusc.sample_data}


def lidar_depth(nusc, cam_token):
    from nuscenes.utils.geometry_utils import view_points
    from pyquaternion import Quaternion

    cam = nusc.get("sample_data", cam_token)
    sample = nusc.get("sample", cam["sample_token"])
    lid = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    pts = (
        np.fromfile(os.path.join(nusc.dataroot, lid["filename"]), dtype=np.float32)
        .reshape(-1, 5)[:, :3]
        .T
    )
    cs_l = nusc.get("calibrated_sensor", lid["calibrated_sensor_token"])
    pts = Quaternion(cs_l["rotation"]).rotation_matrix @ pts + np.array(cs_l["translation"])[:, None]
    ep_l = nusc.get("ego_pose", lid["ego_pose_token"])
    pts = Quaternion(ep_l["rotation"]).rotation_matrix @ pts + np.array(ep_l["translation"])[:, None]
    ep_c = nusc.get("ego_pose", cam["ego_pose_token"])
    pts = Quaternion(ep_c["rotation"]).rotation_matrix.T @ (pts - np.array(ep_c["translation"])[:, None])
    cs_c = nusc.get("calibrated_sensor", cam["calibrated_sensor_token"])
    pts = Quaternion(cs_c["rotation"]).rotation_matrix.T @ (pts - np.array(cs_c["translation"])[:, None])
    depth = pts[2]
    uv = view_points(pts, np.array(cs_c["camera_intrinsic"]), normalize=True)[:2]
    keep = (
        (depth > 3.0)
        & (uv[0] > 1)
        & (uv[0] < cam["width"] - 1)
        & (uv[1] > 1)
        & (uv[1] < cam["height"] - 1)
    )
    return (uv[:, keep].astype(int), depth[keep])
