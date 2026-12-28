import json
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "outputs/w2"
STF = Path(str(_ROOT / "data/SeeingThroughFog/extracted/cam_stereo_left"))
SPL = ROOT / "outputs/stf_splits"
KNEES = np.array([[0, 0], [1023, 1023], [2559, 4095], [3455, 32767], [3967, 65535]], np.float64)
TILE = 32


def decompand(raw):
    return np.interp(raw, KNEES[:, 0], KNEES[:, 1])


def one(args):
    cls, name = args
    f = STF / f"{name}.tiff"
    if not f.exists():
        return (cls, name, None)
    raw = np.asarray(Image.open(f), np.float64)
    lin = decompand(raw)
    c = 0.5 * (lin[0::2, 1::2] + lin[1::2, 0::2])
    b = gaussian_filter(c, 1.0) - gaussian_filter(c, 8.0)
    h = int(c.shape[0] * 0.4)
    rows = []
    sat = raw.max() >= 3960
    for y in range(8, h - TILE, TILE):
        for x in range(8, c.shape[1] - TILE - 8, TILE):
            L = float(c[y : y + TILE, x : x + TILE].mean())
            s = float(b[y : y + TILE, x : x + TILE].std())
            grad = float(
                abs(
                    c[y : y + TILE, x : x + TILE // 2].mean()
                    - c[y : y + TILE, x + TILE // 2 : x + TILE].mean()
                )
            )
            rows.append((L, s, grad, float(raw[2 * y : 2 * (y + TILE), 2 * x : 2 * (x + TILE)].max())))
    return (cls, name, rows)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    jobs = []
    for cls, fn in (
        ("fog", "dense_fog_day.txt"),
        ("light", "light_fog_day.txt"),
        ("clear", "test_clear_day.txt"),
    ):
        names = [l.strip().replace(",", "_") for l in (SPL / fn).read_text().splitlines() if l.strip()]
        have = [x for x in names if (STF / f"{x}.tiff").exists()]
        step = max(1, len(have) // n)
        jobs += [(cls, x) for x in have[::step][:n]]
    with Pool(12) as pool:
        res = pool.map(one, jobs, chunksize=4)
    T = {"fog": [], "light": [], "clear": []}
    nf = {"fog": 0, "light": 0, "clear": 0}
    for cls, name, rows in res:
        if rows:
            T[cls] += [r for r in rows if r[3] < 3900]
            nf[cls] += 1
    out = {"frames": nf}
    edges = [200, 400, 800, 1600, 3200, 6400, 12800, 25600]
    print("Frames", nf, "patches", {k: len(v) for k, v in T.items()})
    for i in range(len(edges) - 1):
        lo, hi = (edges[i], edges[i + 1])
        line = f"Linear intensity {lo}–{hi}"
        d = {}
        for cls in ("clear", "light", "fog"):
            A = np.array([r for r in T[cls] if lo <= r[0] < hi])
            if len(A) < 50:
                line += f" {cls} has too few patches | "
                continue
            r = A[:, 1] / A[:, 0]
            d[cls] = {
                "n": int(len(A)),
                "p10": float(np.percentile(r, 10)),
                "p25": float(np.percentile(r, 25)),
                "p50": float(np.percentile(r, 50)),
                "p75": float(np.percentile(r, 75)),
            }
            line += f" {cls} (n={len(A)}) relative fluctuations at percentiles 10/25/50/75: {100 * d[cls]['p10']:.2f}% {100 * d[cls]['p25']:.2f}% {100 * d[cls]['p50']:.2f}% {100 * d[cls]['p75']:.2f}% | "
        out[f"{lo}-{hi}"] = d
        print(line)
    (W / "stf_texture.json").write_text(json.dumps(out, indent=1))
    print("→", W / "stf_texture.json")


if __name__ == "__main__":
    main()
