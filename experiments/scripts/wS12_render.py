import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wS12_pipe as PP
from wS4_common import (
    GRU_RGB,
    GRU_DEP,
    GAMMA,
    VEIL_SIG,
    SEED_P04,
    q8,
    unit_field,
    add_field,
    emitter_mask_gruber,
)
from wS4_gruber_render import A_C, DN_I

ROOT = Path(__file__).resolve().parent.parent
P04R = ROOT / "outputs" / "p04_prep" / "render_gruber"
OUT12 = ROOT / "outputs" / "p12_prep" / "render_gruber"
EM = {}


def codec(kind, dn):
    if kind == "gamma":
        return (
            lambda Y8: (Y8.astype(np.float64) / 255) ** GAMMA,
            lambda lin: q8(np.clip(lin, 0, 1) ** (1 / GAMMA)),
        )
    return (lambda Y8: PP.decode8(Y8, dn), lambda lin: PP.encode8(np.clip(lin, 0, 1), dn))


def render(sc, dn, V, k, two_way, kind="lut"):
    dec, enc = codec(kind, dn)
    d = np.load(GRU_DEP / f"scene{sc}.npz")["arr_0"].astype(np.float64)
    J8 = np.asarray(Image.open(GRU_RGB / f"scene{sc}_{dn}_clear_{k}.png").convert("RGB"))
    F8 = np.asarray(Image.open(GRU_RGB / f"scene{sc}_{dn}_fog{V}_{k}.png").convert("RGB"))
    t = np.exp(-2.996 * d / V)
    if two_way:
        if sc not in EM:
            EM[sc] = emitter_mask_gruber(sc, dn)
        t_ill = np.where(EM[sc], 1.0, t)[:, :, None]
    else:
        t_ill = 1.0
    S = dec(J8) * t[:, :, None] * t_ill
    B = np.clip(
        gaussian_filter(dec(F8), (VEIL_SIG, VEIL_SIG, 0)) - gaussian_filter(S, (VEIL_SIG, VEIL_SIG, 0)),
        0,
        None,
    )
    X = enc(S + B).astype(np.float64)
    kf = np.sqrt(np.clip(1 - t**2, 0, 1))
    U = kf * unit_field([SEED_P04, 2, sc, DN_I[dn], int(V), int(k)], X.shape[:2])
    return add_field(X, U, A_C[dn])


def check(n_each=3):
    res = []
    for sc, dn, two_way, arm in (
        (4, "day", False, "CA"),
        (2, "night", False, "CA"),
        (2, "night", True, "C2"),
        (4, "night", True, "C2"),
    ):
        for V, k in ((30, 0), (50, 3), (100, 9))[:n_each]:
            mine = render(sc, dn, V, k, two_way, kind="gamma")
            disk = np.asarray(Image.open(P04R / arm / f"scene{sc}_{dn}_fog{V}_{k}.png").convert("RGB"))
            res.append(
                (
                    arm,
                    sc,
                    dn,
                    V,
                    k,
                    bool((mine == disk).all()),
                    int(np.abs(mine.astype(int) - disk.astype(int)).max()),
                )
            )
    for r in res:
        print(r)
    print("all identical:", all((r[5] for r in res)))
    return all((r[5] for r in res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="check")
    a = ap.parse_args()
    if a.mode == "check":
        check()
