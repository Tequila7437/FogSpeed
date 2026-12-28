import multiprocessing as mp
import os
import runpy
import numpy as np
import twin_dataset

lo, hi = (float(x) for x in os.environ["SFOG_VIS_RANGE"].split(","))
assert 1.0 <= lo < hi <= 1000.0, (lo, hi)
assert mp.get_start_method() == "fork", mp.get_start_method()
twin_dataset.SFOG_VIS_RANGE = (lo, hi)
v = np.array(
    [twin_dataset.TwinPairDataset._vis(None, c, si) for c in ("sfog", "sfogb") for si in range(100)]
)
print(
    f"[dense] SFOG_VIS_RANGE={twin_dataset.SFOG_VIS_RANGE} | 200 draws, minimum {v.min():.1f}, median {np.median(v):.1f}, maximum {v.max():.1f}, fraction below 40 m {(v < 40).mean():.2f}",
    flush=True,
)
assert v.min() >= lo - 1e-06 and v.max() <= hi + 1e-06
_orig = twin_dataset.synthetic_fog
_logdir = os.environ.get("DENSE_VIS_LOG", "")
if _logdir:
    os.makedirs(_logdir, exist_ok=True)


def _logged(x, depth_m, vis, uniform=False):
    if _logdir:
        with open(os.path.join(_logdir, f"vis_{os.getpid()}.txt"), "a") as f:
            f.write(f"{vis:.3f}\n")
    return _orig(x, depth_m, vis, uniform=uniform)


twin_dataset.synthetic_fog = _logged
runpy.run_path(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_twin.py"), run_name="__main__"
)
