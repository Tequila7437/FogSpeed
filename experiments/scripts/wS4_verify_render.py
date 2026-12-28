import io
import json
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wS4_common import (
    CER,
    W2,
    OUT,
    GRU_RGB,
    GRU_DEP,
    G8,
    GAMMA,
    table,
    grid,
    range_map,
    frame_path,
    t_map,
    render_S,
    render_N1,
    lin_L,
    q8,
    to_court,
    rd01,
    fid_of,
)

RECS = [
    "03_car/01_night/03_fog/02_20m/01_lights_on/19m",
    "03_car/01_night/03_fog/03_30m/02_lights_off/19m",
]
KS = (0, 1, 2)


def jpeg_bytes(u8, **kw):
    b = io.BytesIO()
    Image.fromarray(u8).save(b, format="JPEG", quality=95, **kw)
    return b.getvalue()


def cmp_px(a_bytes_or_arr, path):
    x = (
        np.asarray(Image.open(io.BytesIO(a_bytes_or_arr)).convert("RGB"), np.int16)
        if isinstance(a_bytes_or_arr, bytes)
        else a_bytes_or_arr.astype(np.int16)
    )
    y = np.asarray(Image.open(path).convert("RGB"), np.int16)
    d = np.abs(x - y)
    return {"max_abs": int(d.max()), "mean_abs": float(d.mean()), "frac_nonzero": float((d > 0).mean())}


def main():
    t0 = time.time()
    T = table()
    rep = {"pillow": Image.__version__, "rehearse": {}, "court": {}, "gruber": {}}
    R1 = json.load(open(W2 / "rehearse_R1.json"))["per_rec"]
    G1 = json.load(open(W2 / "g1_r1l_linear.json"))["per_rec"]
    for rec in RECS:
        r = T[rec]
        tw = r["twin"]
        A = np.median(np.array([f["A_range"] for f in R1[rec]["frames"]]), 0)
        g = float(G1[rec]["gain|2.2"])
        t = t_map(range_map(tw), r["mor"])[:, :, None]
        for k, i, ci in [x for x in grid(T, rec) if x[0] in KS]:
            J = rd01(frame_path(tw, ci))
            f = fid_of(rec, i)
            for cond, E, d in (
                ("synN0", render_S(J, t, A), CER / "synth_N0"),
                ("synN1", render_N1(J, t, A, g), CER / "synth_N1"),
            ):
                b = jpeg_bytes(q8(E))
                disk = (d / f"{f}.jpg").read_bytes()
                rep["rehearse"][f"{cond}|{f}"] = {
                    "bytes_identical": b == disk,
                    **cmp_px(b, d / f"{f}.jpg"),
                    "pre_jpeg_vs_disk": cmp_px(q8(E), d / f"{f}.jpg"),
                }
            b = io.BytesIO()
            to_court(Image.open(CER / "synth_N0" / f"{f}.jpg").convert("RGB")).save(
                b, format="JPEG", quality=95
            )
            cp = CER / "court_g4/H0/frames" / f"synN0__{f}.jpg"
            rep["court"][f"synN0|{f}"] = {
                "bytes_identical": b.getvalue() == cp.read_bytes(),
                **cmp_px(b.getvalue(), cp),
            }
            b = io.BytesIO()
            to_court(Image.open(frame_path(rec, i)).convert("RGB")).save(b, format="JPEG", quality=95)
            cp = CER / "court/H0/frames" / f"{f}.jpg"
            rep["court"][f"fog|{f}"] = {
                "bytes_identical": b.getvalue() == cp.read_bytes(),
                **cmp_px(b.getvalue(), cp),
            }
        print(f"{rec[8:]} finished in {time.time() - t0:.0f} s", flush=True)
    g8A = json.load(open(W2 / "g8_build.json"))["A"]
    for sc, dn, V in ((4, "day", 30), (3, "night", 25)):
        d = np.load(GRU_DEP / f"scene{sc}.npz")["arr_0"].astype(np.float64)
        far = d >= 20.0
        A = np.median(
            np.concatenate([rd01(GRU_RGB / f"scene{sc}_{dn}_fog20_{k}.png")[far] for k in range(10)]), 0
        )
        rep["gruber"][f"A|{sc}|{dn}"] = {
            "recomputed": A.round(4).tolist(),
            "g8_build": g8A[f"{sc}|{dn}"],
            "same_rounded": A.round(4).tolist() == g8A[f"{sc}|{dn}"],
        }
        t = np.exp(-2.996 * d / V)[:, :, None]
        for k in KS:
            J = rd01(GRU_RGB / f"scene{sc}_{dn}_clear_{k}.png")
            F = rd01(GRU_RGB / f"scene{sc}_{dn}_fog{V}_{k}.png")
            S = np.clip(J * t + A * (1 - t), 0, 1)
            L = lin_L(J, t, A)
            g = float((F**GAMMA).mean() / L.mean())
            for fam, I in (
                ("S", S),
                ("L", np.clip(L, 0, 1) ** (1 / GAMMA)),
                ("Lg", np.clip(g * L, 0, 1) ** (1 / GAMMA)),
            ):
                rep["gruber"][f"{fam}|scene{sc}_{dn}_fog{V}_{k}"] = cmp_px(
                    q8(I), G8 / fam / f"scene{sc}_{dn}_fog{V}_{k}.png"
                )
        print(f"scene{sc} {dn} finished in {time.time() - t0:.0f} s", flush=True)
    summ = {}
    for part in ("rehearse", "court", "gruber"):
        v = [x for kk, x in rep[part].items() if not kk.startswith("A|")]
        summ[part] = {
            "n": len(v),
            "bytes_identical": sum((bool(x.get("bytes_identical")) for x in v))
            if part != "gruber"
            else None,
            "pixel_identical": sum((x["max_abs"] == 0 for x in v)),
            "max_abs": max((x["max_abs"] for x in v)),
            "mean_abs_max": max((x["mean_abs"] for x in v)),
        }
    rep["summary"] = summ
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "verify_render.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    for p, s in summ.items():
        print(p, s)
    print("→", OUT / "verify_render.json", f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
