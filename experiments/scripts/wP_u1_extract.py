import argparse
import io
import json
import pickle
import sys
from pathlib import Path
import numpy as np
import torch


class BoxStub:
    def __setstate__(self, st):
        self.__dict__.update(st)


def load_bytes(b):
    return torch.load(io.BytesIO(b), map_location="cpu", weights_only=True)


SEEN = set()
EXTRA = {
    ("mmdet3d.core.bbox.structures.lidar_box3d", "LiDARInstance3DBoxes"): BoxStub,
    ("torch.storage", "_load_from_bytes"): load_bytes,
    ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
    ("collections", "OrderedDict"): __import__("collections").OrderedDict,
    ("torch", "device"): torch.device,
}
NP_OK = {"_reconstruct", "ndarray", "dtype", "scalar"}


class Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        SEEN.add((module, name))
        if (module, name) in EXTRA:
            return EXTRA[module, name]
        if module in ("numpy.core.multiarray", "numpy._core.multiarray", "numpy") and name in NP_OK:
            import importlib

            return getattr(importlib.import_module(module), name)
        if module == "copyreg" and name == "_reconstructor":
            return __import__("copyreg")._reconstructor
        if module == "_codecs" and name == "encode":
            return __import__("_codecs").encode
        if module == "builtins" and name in ("object", "set", "frozenset", "slice"):
            return getattr(__import__("builtins"), name)
        raise pickle.UnpicklingError(f"Disallowed pickle class {module}.{name}")


def arr(x):
    if x is None:
        return None
    while isinstance(x, (list, tuple)) and len(x) == 1:
        x = x[0]
    if isinstance(x, BoxStub):
        x = x.tensor
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--det-min", type=float, default=0.15)
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    for f in a.files:
        with open(f, "rb") as fh:
            res = Restricted(fh).load()
        meta_keys = []
        if isinstance(res, dict):
            meta_keys = [k for k in res if k != "bbox_results"]
            res = res["bbox_results"]
        if a.probe:
            print(Path(f).name, "Samples", len(res), "Other top-level keys", meta_keys, "Classes accepted", sorted(SEEN))
            r = res[len(res) // 2]
            for k, v in r.items():
                x = arr(v) if not isinstance(v, (str, dict, list, tuple)) else v
                print(
                    "   ",
                    k,
                    type(v).__name__,
                    x.shape if hasattr(x, "shape") else len(x) if hasattr(x, "__len__") else x,
                )
            continue
        out = []
        for r in res:
            tb = arr(r.get("boxes_3d"))
            ts = arr(r.get("scores_3d"))
            tl = arr(r.get("labels_3d"))
            ti = arr(r.get("track_ids"))
            db = arr(r.get("boxes_3d_det"))
            ds = arr(r.get("scores_3d_det"))
            dl = arr(r.get("labels_3d_det"))
            trk = (
                []
                if tb is None or len(tb) == 0
                else np.round(
                    np.concatenate([tb[:, :9], ts[:, None], tl[:, None], ti[:, None]], 1), 3
                ).tolist()
            )
            det = []
            if db is not None and len(db):
                m = ds >= a.det_min
                det = np.round(
                    np.concatenate([db[m][:, :2], ds[m][:, None], dl[m][:, None]], 1), 3
                ).tolist()
            pl = lambda k: (
                np.round(arr(r[k]).astype(float), 4).tolist() if r.get(k) is not None else None
            )
            out.append(
                {
                    "token": r.get("token"),
                    "trk": trk,
                    "det": det,
                    "plan": pl("planning_traj"),
                    "plan_gt": pl("planning_traj_gt"),
                    "command": pl("command"),
                    "l2": pl("planning_l2"),
                    "mask": pl("planning_mask"),
                }
            )
        dst = Path(a.outdir or Path(f).parent) / (
            "det_" + Path(f).stem.replace("results_", "") + ".json"
        )
        dst.write_text(json.dumps(out))
        print("→", dst, len(out), "samples, total tracked boxes", sum((len(o["trk"]) for o in out)), flush=True)


if __name__ == "__main__":
    main()
