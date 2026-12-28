import argparse
import io
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "outputs/w2"
sys.path.insert(0, str(ROOT / "scripts"))
import wP_fog2 as F
import wP_g9b_build as Gb
from wP_g9_band import bp, crop

KS = (0, 1, 2, 3, 4, 5)
ARMS = {"F1": 1.0, "F2": 2.0}
G = {}


def enc(x8):
    buf = io.BytesIO()
    Image.fromarray(x8).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def dec(b):
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), np.float64)


def one(job):
    sc, pool, si, Vs, box = job
    pd = ROOT / "data" / f"twin_pairs_{pool}"
    out = {}
    cb = G["c_band"]
    front = f"{si:02d}13_0.jpg"
    for ci in range(3):
        for fi in range(4):
            n = f"{si:02d}{ci}{fi}_0.jpg"
            EJ, d = F.load(pd, n)
            for k in KS:
                XS = np.asarray(Image.open(pd / f"c1S_{k}" / n).convert("RGB"), np.float64)
                t = np.exp(-(3.912 / Vs[k]) * d)
                kk = np.sqrt(np.clip(1 - t**2, 0, 1))
                Fd = [
                    (
                        kk
                        * Gb.unit_field(np.random.default_rng([2921, si, ci, fi, k, r]), XS.shape[:2])
                        / cb
                    )[:, :, None]
                    for r in range(2 if n == front else 1)
                ]
                for arm, tg in ARMS.items():
                    (pd / f"c1{arm}_{k}" / n).write_bytes(enc(Gb.Bd.u8(XS + tg * Fd[0])))
                if n == front and box is not None:
                    x0, y0, x1, y1 = [int(round(v)) for v in box]
                    roi = (max(y0, 0), min(y1, XS.shape[0] - 1), max(x0, 0), min(x1, XS.shape[1] - 1))
                    if roi[1] - roi[0] >= 8 and roi[3] - roi[2] >= 8:
                        Jc, sl = crop(EJ * 255, roi, XS.shape[:2])
                        hj = bp(Jc, 2, 16)[sl]
                        jb = hj - hj.mean()
                        hs = bp(crop(XS, roi, XS.shape[:2])[0], 2, 16)[sl]
                        m = {
                            "a": float(((hs - hs.mean()) * jb).mean() / jb.std()),
                            "aJ": float(jb.std()),
                        }
                        for arm, tg in ARMS.items():
                            X = [
                                bp(
                                    crop(dec(enc(Gb.Bd.u8(XS + tg * Fd[r]))), roi, XS.shape[:2])[0],
                                    2,
                                    16,
                                )[sl]
                                for r in range(2)
                            ]
                            m[f"s_{arm}"] = float((X[0] - X[1]).std() / math.sqrt(2))
                        out[str(k)] = m
    return (sc, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    S = json.load(open(W / "c1_build.json"))["scenes"]
    clean = json.load(open(W / "c1_clean_scenes.json"))
    cb, cp = Gb.calib()
    G["c_band"] = cb
    jobs = []
    plans = {}
    for sc in clean:
        v = S[sc]
        jobs.append((sc, v["pool"], v["si"], v["V"], v.get("box")))
        plans.setdefault(v["pool"], {})[str(v["si"])] = [
            f"c1{arm}_{k}" for arm in ("F2", "F1") for k in KS
        ]
    for pool in plans:
        for arm in ARMS:
            for k in KS:
                (ROOT / "data" / f"twin_pairs_{pool}" / f"c1{arm}_{k}").mkdir(exist_ok=True)
    with Pool(a.workers) as pool:
        res = dict(pool.imap_unordered(one, jobs, chunksize=1))
    for p, sc in plans.items():
        (W / f"g9c_plan_{p}.json").write_text(
            json.dumps(
                {
                    "court": "g9c",
                    "pairs_dir": f"data/twin_pairs_{p}",
                    "scenes": sc,
                    "n_scene_conds": sum((len(x) for x in sc.values())),
                }
            )
        )
    (W / "g9c_build.json").write_text(
        json.dumps({"c_band": cb, "scenes": res, "levels": [0.4, 0.2, 0.1, 0.05, 0.025, 0.0125]})
    )
    m = [x for v in res.values() for x in v.values()]
    print(
        "Scenes",
        len(res),
        "by pool",
        {p: len(s) for p, s in plans.items()},
        "scene and condition pairs",
        sum((sum((len(x) for x in s.values())) for s in plans.values())),
    )
    if m:
        print(
            f"{len(m)} lead vehicle boxes | median band fluctuations after encoding F1 {np.median([x['s_F1'] for x in m]):.2f}, F2 {np.median([x['s_F2'] for x in m]):.2f} | median amplitude {np.median([x['a'] for x in m]):.2f}"
        )


if __name__ == "__main__":
    main()
