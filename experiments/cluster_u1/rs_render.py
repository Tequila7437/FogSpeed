import argparse
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

CAMS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]
TG = {"F05": 0.5, "F1": 1.0, "F2": 2.0}
SIGC = 3.0
G = {}


def unit_field(rng, shape):
    return gaussian_filter(rng.standard_normal(shape), SIGC)


def calib():
    rng = np.random.default_rng(2891)
    f = unit_field(rng, (1200, 1600))
    b = (gaussian_filter(f, 2.0) - gaussian_filter(f, 16.0))[100:-100, 100:-100]
    return (float(b.std()), float(f.std()))


def one(job):
    court, ci, cam, base, vis, arms, fam = job
    court = Path(court)
    d = (
        np.asarray(Image.open(court / "depth_m" / cam / base.replace(".jpg", ".png")), dtype=np.float64)
        / 100.0
    )
    out = []
    for V in vis:
        XS = np.asarray(
            Image.open(court / f"fog{fam}_v{int(V)}" / "samples" / cam / base).convert("RGB"), np.float64
        )
        t = np.exp(-(3.912 / V) * d)
        k = np.sqrt(np.clip(1 - t**2, 0, 1))
        seed = [2941, ci, int(base.split("__")[-1].split(".")[0]) % 2**31, int(V)]
        F = (k * unit_field(np.random.default_rng(seed), XS.shape[:2]) / G["c_band"])[:, :, None]
        for arm in arms:
            X = np.clip(np.rint(XS + TG[arm] * F), 0, 255).astype(np.uint8)
            Image.fromarray(X).save(
                court / f"fog{fam}{arm}_v{int(V)}" / "samples" / cam / base, quality=95
            )
        out.append(float((TG[arms[0]] * F).std()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--court", required=True)
    ap.add_argument("--vis", default="20,40,80")
    ap.add_argument("--arms", default="F2")
    ap.add_argument("--base", default="L")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    court = Path(a.court)
    vis = [float(v) for v in a.vis.split(",")]
    arms = a.arms.split(",")
    cb, cp = calib()
    G["c_band"] = cb
    print(f"Calibration | band standard deviation {cb:.4f}, pixel standard deviation {cp:.4f}, pixel equivalent for a unit band deviation {cp / cb:.2f}", flush=True)
    for V in vis:
        for arm in arms:
            for cam in CAMS:
                (court / f"fog{a.base}{arm}_v{int(V)}" / "samples" / cam).mkdir(
                    parents=True, exist_ok=True
                )
    jobs = [
        (str(court), ci, cam, dp.name.replace(".png", ".jpg"), vis, arms, a.base)
        for ci, cam in enumerate(CAMS)
        for dp in sorted((court / "depth_m" / cam).glob("*.png"))
    ]
    print(f"Rendering {len(jobs)} images × {len(vis)} levels × {len(arms)} conditions", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = pool.map(one, jobs, chunksize=8)
    print(
        f"Processed {len(jobs)} images in {time.time() - t0:.0f} s | median pixel standard deviation of added fluctuations ({arms[0]}) = {np.median([x for r in res for x in r]):.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
