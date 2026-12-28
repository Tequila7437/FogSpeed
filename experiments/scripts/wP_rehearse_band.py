import argparse
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "outputs/w2"
sys.path.insert(0, str(ROOT / "scripts"))
from wR_common import load_table, mean_image

PAD = 60
NF = 60
LAGS = (1, 10, 50)
G = {}


def bp(x):
    return gaussian_filter(x, (2, 2, 0)) - gaussian_filter(x, (16, 16, 0))


def rd(p):
    return np.asarray(Image.open(p).convert("RGB"), np.float64)


def one(rec):
    root = G["root"]
    r = G["T"][rec]
    tw = r["twin"] or rec
    dp = root / "depth" / (tw.replace("/", "__") + ".npz")
    if not dp.exists():
        return (rec, None)
    m = np.load(dp)["face"] == 5
    if m.sum() < 500:
        return (rec, None)
    ys, xs = np.where(m)
    y0, y1, x0, x1 = (
        max(ys.min() - PAD, 0),
        min(ys.max() + PAD + 1, m.shape[0]),
        max(xs.min() - PAD, 0),
        min(xs.max() + PAD + 1, m.shape[1]),
    )
    mk = m[y0:y1, x0:x1]
    files = sorted((root / "frames" / rec / "rgb").glob("*.jpg"))
    n = len(files)
    if n < 20:
        return (rec, None)
    idx = sorted(
        set(
            list(range(min(NF, n)))
            + [k + lag for k in range(0, min(NF, n), 5) for lag in LAGS if k + lag < n]
        )
    )
    F = {k: rd(files[k])[y0:y1, x0:x1] for k in idx}
    H = {k: bp(v) for k, v in F.items()}
    out = {
        "n": n,
        "box": [int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())],
        "mask_px": int(m.sum()),
        "B": float(np.mean([F[k][mk].mean() for k in range(min(NF, n))])),
        "pix": float(
            np.mean([(F[k] - F[k + 1])[mk].std() / math.sqrt(2) for k in range(min(NF, n) - 1)])
        ),
    }
    jb = None
    if r["twin"] or r["weather"] == "clear":
        Jm = mean_image(root, tw)[y0:y1, x0:x1]
        hj = bp(Jm)
        jb = hj - hj[mk].mean(axis=0)
        out["aJ"] = float(jb[mk].std())
        out["a"] = float(
            np.mean(
                [
                    ((H[k] - H[k][mk].mean(axis=0)) * jb)[mk].mean() / jb[mk].std()
                    for k in range(min(NF, n))
                ]
            )
        )
        out["a_sd"] = float(
            np.std(
                [
                    ((H[k] - H[k][mk].mean(axis=0)) * jb)[mk].mean() / jb[mk].std()
                    for k in range(min(NF, n))
                ]
            )
        )
    for lag in LAGS:
        pairs = [
            (k, k + lag)
            for k in (range(min(NF, n) - 1) if lag == 1 else range(0, min(NF, n), 5))
            if k + lag in H
        ]
        st, sp = ([], [])
        for i, j in pairs:
            d = H[i] - H[j]
            d = d - d[mk].mean(axis=0)
            st.append(d[mk].std() / math.sqrt(2))
            if jb is not None:
                beta = float((d * jb)[mk].sum() / (jb * jb)[mk].sum())
                sp.append((d - beta * jb)[mk].std() / math.sqrt(2))
        out[f"s{lag}"] = float(np.mean(st))
        out[f"s{lag}_perp"] = float(np.mean(sp)) if sp else None
    out["dmean"] = float(
        np.mean([abs(F[k][mk].mean() - F[k + 1][mk].mean()) for k in range(min(NF, n) - 1)])
    )
    return (rec, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    root = Path(a.root)
    T = {r["rec"]: r for r in load_table(root)["recordings"]}
    G.update({"root": root, "T": T})
    recs = [k for k, r in T.items() if r["weather"] in ("fog", "clear")]
    with Pool(a.jobs, initializer=G.update, initargs=({"root": root, "T": T},)) as pool:
        res = dict(pool.imap_unordered(one, recs, chunksize=1))
    res = {k: v for k, v in res.items() if v}
    (W / "rehearse_band.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(
        "Recording | time of day and lighting | distance and MOR | nominal transmittance | mask pixels | brightness B | amplitude a (clear detail aJ) | band fluctuations at lags 1/10/50 | orthogonal component at lag 1 | per pixel | difference in mask means across consecutive frames"
    )
    for k in sorted(
        res,
        key=lambda k: (T[k]["daynight"], str(T[k]["light"]), T[k]["dist"], T[k]["mor"] or 1000000000.0),
    ):
        r = T[k]
        v = res[k]
        t = math.exp(-2.996 * r["dist"] / r["mor"]) if r["mor"] else 1.0
        print(
            f"{k[7:]:50s} | {r['daynight']} {str(r['light'])} | {r['dist']:.0f} m {('MOR %d' % r['mor'] if r['mor'] else 'clear'):7s} | t {t:.3f} | {v['mask_px']} | B {v['B']:.0f} | a "
            + (f"{v['a']:.2f} ± {v['a_sd']:.2f}(aJ {v['aJ']:.1f})" if "a" in v else "  —  ")
            + f" | s {v['s1']:.2f} {v['s10']:.2f} {v['s50']:.2f} | "
            + (f"{v['s1_perp']:.2f}" if v.get("s1_perp") is not None else " — ")
            + f" | {v['pix']:.2f} | {v['dmean']:.2f}"
        )
    print("→", W / "rehearse_band.json")


if __name__ == "__main__":
    main()
