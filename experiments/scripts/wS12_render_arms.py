import argparse
import json
import re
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
    GRU_DCAR,
    GRU_LEVELS,
    VEIL_SIG,
    SEED_P04,
    unit_field,
    add_field,
    emitter_mask_gruber,
)
from wS4_gruber_render import A_C, DN_I
from wS12_render import render as render_ref
from wS12_kcal import depth, rd8, band, slope
from wS12_teff import CAR_BOX

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/p12_prep/render_gruber"
ALPHA = {2: 0.867, 3: 0.676, 4: 0.759}
DAY_ARMS, NIGHT_ARMS = (("PNA", "KA", "KA0"), ("PN2", "PN2a", "PN2a0"))
EM = {}


def alpha_from_bg(sc):
    rows = json.loads((ROOT / "outputs/p12_prep/galpha" / f"galpha_s{sc}_night_2way.json").read_text())
    D = GRU_DCAR[sc]
    a = [r["alpha"] for r in rows if 0.75 * D <= r["d"] <= 1.33 * D and np.isfinite(r["alpha"])]
    return (float(np.median(a)), len(a))


def ann2(sc):
    d = depth(sc)
    D = GRU_DCAR[sc]
    y0, y1, x0, x1 = CAR_BOX[sc]
    m = np.zeros_like(d, bool)
    m[max(0, y0 - 80) : y1 + 80, max(0, x0 - 80) : x1 + 80] = True
    m[y0:y1, x0:x1] = False
    return m & (d >= 0.9 * D) & (d <= 1.2 * D) & (d >= 12.0) & PP.RECT_VALID


def G(x):
    return gaussian_filter(x, (VEIL_SIG, VEIL_SIG, 0))


def fluct(X8, sc, dn, V, k, t2d):
    U = np.sqrt(np.clip(1 - t2d**2, 0, 1)) * unit_field(
        [SEED_P04, 2, sc, DN_I[dn], int(V), int(k)], X8.shape[:2]
    )
    return add_field(X8.astype(np.float64), U, A_C[dn])


def enc(lin, dn):
    return PP.encode8(np.clip(lin, 0, 1), dn)


def sample(sc, dn, V, k):
    d = depth(sc)
    t = np.exp(-2.996 * d / V)
    Jl = PP.decode8(rd8(GRU_RGB / f"scene{sc}_{dn}_clear_{k}.png"), dn)
    Fl = PP.decode8(rd8(GRU_RGB / f"scene{sc}_{dn}_fog{V}_{k}.png"), dn)
    return (t, Jl, Fl)


def day_base(sc, V, k):
    t, Jl, Fl = sample(sc, "day", V, k)
    S = Jl * t[:, :, None]
    GS = G(S)
    GF = G(Fl)
    return (t, S, GS, GF)


def day_compose(S, GS, GF, g):
    if g == 1.0:
        return enc(S + np.clip(GF - GS, 0, None), "day")
    Sg = g * S
    return enc(Sg + np.clip(GF - G(Sg), 0, None), "day")


def g_local(sc, V):
    m = ann2(sc)
    Rb, Bb = ([], [])
    for k in range(10):
        t, S, GS, GF = day_base(sc, V, k)
        Rb.append(band(rd8(GRU_RGB / f"scene{sc}_day_fog{V}_{k}.png")))
        Bb.append(band(day_compose(S, GS, GF, 1.0)))
    return (slope(np.mean(Rb, 0), np.mean(Bb, 0), m), int(m.sum()))


def night_compose(sc, t, Jl, Fl, alpha):
    if sc not in EM:
        EM[sc] = emitter_mask_gruber(sc, "night")
    em = EM[sc][:, :, None]
    ta = t[:, :, None] if alpha == 1.0 else (t**alpha)[:, :, None]
    S = Jl * ta * np.where(em, 1.0, ta)
    return enc(S + np.clip(G(Fl) - G(S), 0, None), "night")


TARGET = [OUT]


def write(arm, sc, dn, V, k, img):
    p = TARGET[0] / arm / f"scene{sc}_{dn}_fog{V}_{k}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(p)


def run(dn, scenes, levels, ks, log):
    for sc in scenes:
        for V in levels:
            t0 = time.time()
            rec = {}
            if dn == "day":
                g, n = g_local(sc, V)
                rec.update(g=g, ann_px=n)
                for k in ks:
                    t, S, GS, GF = day_base(sc, V, k)
                    write("PNA", sc, dn, V, k, fluct(day_compose(S, GS, GF, 1.0), sc, dn, V, k, t))
                    K0 = day_compose(S, GS, GF, g)
                    write("KA0", sc, dn, V, k, K0)
                    write("KA", sc, dn, V, k, fluct(K0, sc, dn, V, k, t))
            else:
                a = ALPHA[sc]
                rec.update(alpha=a)
                for k in ks:
                    t, Jl, Fl = sample(sc, dn, V, k)
                    write("PN2", sc, dn, V, k, fluct(night_compose(sc, t, Jl, Fl, 1.0), sc, dn, V, k, t))
                    Pa = night_compose(sc, t, Jl, Fl, a)
                    write("PN2a0", sc, dn, V, k, Pa)
                    write("PN2a", sc, dn, V, k, fluct(Pa, sc, dn, V, k, t))
            rec["sec"] = round(time.time() - t0, 1)
            log[f"s{sc}_{dn}_V{V}"] = rec
            print(f"[{time.strftime('%H:%M:%S')}] s{sc} {dn} V{V} {rec}", flush=True)


def check():
    res = []
    for sc, V, k in ((4, 30, 0), (2, 50, 3), (3, 100, 9)):
        t, S, GS, GF = day_base(sc, V, k)
        a = fluct(day_compose(S, GS, GF, 1.0), sc, "day", V, k, t)
        b = render_ref(sc, "day", V, k, two_way=False, kind="lut")
        res.append(("PNA==render_lut", sc, V, k, bool((a == b).all())))
        t, Jl, Fl = sample(sc, "night", V, k)
        a = fluct(night_compose(sc, t, Jl, Fl, 1.0), sc, "night", V, k, t)
        b = render_ref(sc, "night", V, k, two_way=True, kind="lut")
        res.append(("PN2==render_lut", sc, V, k, bool((a == b).all())))
    for r in res:
        print(r)
    ok = all((r[-1] for r in res))
    print("CHECK_OK" if ok else "CHECK_FAIL")
    return ok


def prereg_gate(marker):
    if marker != "P0-12":
        raise SystemExit("Select this protocol with --prereg P0-12")
    return marker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="check")
    ap.add_argument("--dn", default="day")
    ap.add_argument("--scenes", default="2,3,4")
    ap.add_argument("--prereg", default="")
    a = ap.parse_args()
    scenes = [int(x) for x in a.scenes.split(",")]
    if a.mode == "check":
        check()
        return
    for sc in scenes:
        if a.dn == "night" and ALPHA[sc] is None:
            raise SystemExit(f"ALPHA[{sc}] has no fixed value")
    log = {}
    if a.mode == "smoke":
        TARGET[0] = OUT.parent / "smoke_gruber"
        run(a.dn, [4], [30, 50, 100], [0], log)
        tag = "smoke"
    else:
        prereg_gate(a.prereg)
        run(a.dn, scenes, GRU_LEVELS, range(10), log)
        tag = "full"
    TARGET[0].mkdir(parents=True, exist_ok=True)
    (TARGET[0] / f"render_log_{tag}_{a.dn}_{a.scenes.replace(',', '')}.json").write_text(
        json.dumps(log, indent=1)
    )


if __name__ == "__main__":
    main()
