import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image

CAMS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]
AIR = np.array([0.81, 0.8, 0.83])


def lin(E):
    return np.where(E <= 0.04045, E / 12.92, ((E + 0.055) / 1.055) ** 2.4)


def enc(L):
    return np.where(L <= 0.0031308, 12.92 * L, 1.055 * np.clip(L, 0, None) ** (1 / 2.4) - 0.055)


def fog(EJ, d, V, model, LJ=None):
    t = np.exp(-(3.912 / V) * d)[:, :, None]
    if model == "S":
        return (np.clip(EJ * t + AIR * (1 - t), 0, 1), 1.0)
    L = LJ * t + lin(AIR) * (1 - t)
    g = 1.0
    if model == "LE":
        g = float(LJ.mean() / L.mean())
        L = L * g
    return (np.clip(enc(L), 0, 1), g)


def one(job):
    court, cam, base, vis, fams = job
    court = Path(court)
    gains = {}
    EJ = (
        np.asarray(Image.open(court / "clear" / "samples" / cam / base).convert("RGB"), dtype=np.float64)
        / 255
    )
    d = (
        np.asarray(Image.open(court / "depth_m" / cam / base.replace(".jpg", ".png")), dtype=np.float64)
        / 100.0
    )
    LJ = lin(EJ)
    for V in vis:
        for m in fams:
            dst = court / f"fog{m}_v{int(V)}" / "samples" / cam / base
            E, g = fog(EJ, d, V, m, LJ)
            Image.fromarray((E * 255).astype(np.uint8)).save(dst, quality=95)
            gains[f"{m}_v{int(V)}"] = g
    return (f"{cam}/{base}", gains)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--court", required=True)
    ap.add_argument("--vis", default="20,40,80")
    ap.add_argument("--fams", default="S,L,LE")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    court = Path(a.court)
    vis = [float(v) for v in a.vis.split(",")]
    fams = a.fams.split(",")
    for V in vis:
        for m in fams:
            for cam in CAMS:
                (court / f"fog{m}_v{int(V)}" / "samples" / cam).mkdir(parents=True, exist_ok=True)
    jobs = [
        (str(court), cam, dp.name.replace(".png", ".jpg"), vis, fams)
        for cam in CAMS
        for dp in sorted((court / "depth_m" / cam).glob("*.png"))
    ]
    miss = [j for j in jobs if not (court / "clear" / "samples" / j[1] / j[2]).exists()]
    if miss:
        raise SystemExit(f"Missing {len(miss)} clear images, including {miss[0][1]}/{miss[0][2]}")
    if a.limit:
        jobs = jobs[:: max(1, len(jobs) // a.limit)][: a.limit]
    print(f"Rendering {len(jobs)} images × {len(vis) * len(fams)} conditions", flush=True)
    t0 = time.time()
    G = {}
    with Pool(a.workers) as pool:
        for i, (k, g) in enumerate(pool.imap_unordered(one, jobs, chunksize=8)):
            G[k] = g
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1} images, {(time.time() - t0) / (i + 1):.3f} s per image", flush=True)
    if not a.limit:
        (court / "u1_gains.json").write_text(json.dumps(G))
    for V in vis:
        if "LE" in fams:
            print(
                f"Visibility {int(V)} | median LE gain {np.median([g[f'LE_v{int(V)}'] for g in G.values()]):.3f}",
                flush=True,
            )
    print(f"Rendered {len(jobs)} images in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
