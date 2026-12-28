import argparse
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wS12_pipe as PP
from wS4_common import GRU_RGB

OUT = Path(__file__).resolve().parent.parent / "outputs" / "p12_prep" / "noise"


def stack(sc, dn, cond):
    return np.stack(
        [
            np.asarray(
                Image.open(GRU_RGB / f"scene{sc}_{dn}_{cond}_{k}.png").convert("RGB"), np.float64
            ).mean(2)
            for k in range(10)
        ]
    )


def band(x):
    return gaussian_filter(x, 2) - gaussian_filter(x, 16)


def stats(S, mask, edges):
    mu = S.mean(0)
    sd = S.std(0, ddof=1)
    R = S - mu
    rb = np.stack([band(r) for r in R])
    bsd = rb.std(0, ddof=1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = mask & (mu >= lo) & (mu < hi)
        if m.sum() < 2000:
            out.append(None)
            continue
        out.append(
            {
                "lo": lo,
                "hi": hi,
                "n": int(m.sum()),
                "sd": float(np.median(sd[m])),
                "band_sd": float(np.median(bsd[m])),
            }
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=int, default=1)
    ap.add_argument("--dn", default="day")
    ap.add_argument("--fog", default="20,30,50")
    a = ap.parse_args()
    sc, dn = (a.scene, a.dn)
    edges = list(range(0, 256, 16)) + [256]
    C = stack(sc, dn, "clear")
    smooth = uniform_filter(np.abs(band(C.mean(0))), 15) < 1.5
    mask = smooth & PP.RECT_VALID & (C.max(0) < 250)
    res = {"scene": sc, "dn": dn, "clear": stats(C, mask, edges)}
    print(
        f"scene{sc} {dn}: frame-to-frame noise (median over smooth pixels) by mean code level; sd | band_sd"
    )
    hdr = "level    clear        " + "  ".join((f"fog{v:<9s}" for v in a.fog.split(",")))
    print(hdr)
    fogs = {}
    for v in a.fog.split(","):
        F = stack(sc, dn, f"fog{v}")
        mF = PP.RECT_VALID & (F.max(0) < 250) & (uniform_filter(np.abs(band(F.mean(0))), 15) < 1.5)
        fogs[v] = stats(F, mF, edges)
    res["fog"] = fogs
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        c = res["clear"][i]
        cells = [f"{c['sd']:.2f}|{c['band_sd']:.2f}({c['n'] // 1000}k)" if c else "     -      "]
        for v in fogs:
            f = fogs[v][i]
            cells.append(f"{f['sd']:.2f}|{f['band_sd']:.2f}({f['n'] // 1000}k)" if f else "     -      ")
        if any((x.strip() != "-" for x in cells)):
            print(f"{lo:3d}-{hi:<3d}  " + "  ".join((f"{x:13s}" for x in cells)))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"noise_s{sc}_{dn}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
