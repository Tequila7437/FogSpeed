import argparse
import io
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wS10_common import (
    OUT10,
    P04,
    GRU_RGB,
    GRU_DEP,
    G8,
    GAMMA,
    GRU_LEVELS,
    GRU_EXTRA,
    GRU_ROI,
    rd01,
    rd255,
    gru_source_mask,
    gru_glow_field,
    render_gru_glow,
    render_gru_gain,
    gru_clipped_emitters,
    tail_gain_loso,
    glow,
    prereg_gate,
)
from wS4_common import unit_field, add_field, band, perp_fluct, amp_along, roi_crop, SEED_P04
from wS4_gruber_render import airlight_g8, A_C, DN_I

SCENES = (2, 3, 4)
ARMS = ("H2e", "H4r")
KG = np.load(OUT10 / "kernels_gruber.npz")
SMOKE_N = [(sc, V) for sc in SCENES for V in (14, 20, 30, 50)]
SMOKE_D = [(3, 30), (4, 30)]


def depth(sc):
    return np.load(GRU_DEP / f"scene{sc}.npz")["arr_0"].astype(np.float64)


_C = {}


def scene_fixed(sc, dn):
    if (sc, dn) not in _C:
        d = depth(sc)
        src = gru_source_mask(sc, dn)
        Jm = np.mean([rd01(GRU_RGB / f"scene{sc}_{dn}_clear_{k}.png") for k in range(10)], 0)
        _C[sc, dn] = {
            "d": d,
            "A": airlight_g8(sc, dn, d),
            "src": src,
            "Jm": Jm,
            "d_src": float(np.median(d[src])) if src.any() else float("nan"),
        }
    return _C[sc, dn]


def glow_cell(sc, dn, V, t, zero=False):
    fx = scene_fixed(sc, dn)
    if not fx["src"].any():
        return (np.zeros(fx["Jm"].shape), {"kernel": "none (no source px)"})
    K = KG[f"V{max(V, 20)}"].astype(np.float64)
    return (
        gru_glow_field(fx["Jm"], t, fx["src"], np.zeros_like(K) if zero else K),
        {"kernel": f"empirical V{max(V, 20)}"},
    )


_G = {}


def gain_map(sc, unit=False):
    key = (sc, unit)
    if key not in _G:
        Gm = np.ones(scene_fixed(sc, "night")["Jm"].shape)
        info = {"gain": [1.0, 1.0, 1.0], "unit": True}
        if not unit:
            g, info = tail_gain_loso(sc, airlight_g8)
            Gm[gru_clipped_emitters(sc)] = g
            info = {**info, "gain": g.tolist(), "n_px_corrected": int(gru_clipped_emitters(sc).sum())}
        _G[key] = (Gm, info)
    return _G[key]


def render_cell(arm, sc, dn, V, ks, zero=False):
    fx = scene_fixed(sc, dn)
    t = np.exp(-2.996 * fx["d"] / V)
    kf = np.sqrt(np.clip(1 - t**2, 0, 1))
    out = {}
    if arm == "H2e":
        Gf, info = glow_cell(sc, dn, V, t, zero)
    else:
        Gm, info = gain_map(sc, unit=zero)
    for k in ks:
        J = rd01(GRU_RGB / f"scene{sc}_{dn}_clear_{k}.png")
        XL = (
            render_gru_glow(J, t, fx["A"], Gf) if arm == "H2e" else render_gru_gain(J, t, fx["A"], Gm)
        ).astype(np.float64)
        U = kf * unit_field([SEED_P04, 2, sc, DN_I[dn], int(V), int(k)], XL.shape[:2])
        b = io.BytesIO()
        Image.fromarray(add_field(XL, U, A_C[dn])).save(b, format="PNG")
        out[f"scene{sc}_{dn}_fog{V}_{k}.png"] = b.getvalue()
    info = dict(info)
    info["src_px"] = int(fx["src"].sum())
    if arm == "H2e":
        info["glow_max_lin"] = float(Gf.max())
    return (out, info)


def p04_path(arm, sc, dn, V, k):
    n = f"scene{sc}_{dn}_fog{V}_{k}.png" if V else f"scene{sc}_{dn}_clear_{k}.png"
    if arm == "real":
        return GRU_RGB / n
    if arm == "S" and V >= 20:
        return G8 / "S" / n
    return P04 / "render_gruber" / arm / n


def check():
    rep = {}
    z = glow(np.random.default_rng(0).random((64, 80, 3)), np.zeros((41, 41)))
    rep["fft_zero_kernel_exact_zero"] = bool(np.all(z == 0.0))
    same = {a: [] for a in ARMS}
    for dn, cases in (
        ("night", [(sc, V) for sc in SCENES for V in (14, 25, 30, 50)]),
        ("day", [(3, 30), (4, 14)]),
    ):
        for sc, V in cases:
            for arm in ARMS:
                if dn == "day" and arm == "H4r":
                    continue
                imgs, _ = render_cell(arm, sc, dn, V, (0, 1, 2), zero=True)
                for n, b in imgs.items():
                    same[arm].append(b == p04_path("C", sc, dn, V, 0).with_name(n).read_bytes())
    rep.update(
        {
            "H2e_zero_kernel_reproduces_P04_C_bytes": f"{sum(same['H2e'])}/{len(same['H2e'])}",
            "H4r_unit_gain_reproduces_P04_C_bytes": f"{sum(same['H4r'])}/{len(same['H4r'])}",
        }
    )
    ok = rep["fft_zero_kernel_exact_zero"] and all((all(v) for v in same.values()))
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    (OUT10 / "check_gruber.json").write_text(
        json.dumps({**rep, "CHECK_OK": bool(ok)}, ensure_ascii=False, indent=1)
    )
    print("CHECK_OK" if ok else "CHECK_FAIL")
    return ok


def image_quantities(out, cases, dn, arms):
    rep = {}
    for sc, V in cases:
        fx = scene_fixed(sc, dn)
        src = fx["src"]
        dist = distance_transform_edt(~src) if src.any() else None
        ring = (dist > 0) & (dist <= 20) if dist is not None else None
        row = {}
        cm = gru_clipped_emitters(sc) if dn == "night" else np.zeros(src.shape, bool)
        for arm in arms:
            if arm == "real" and V < 20:
                continue
            X = [
                rd255(
                    p04_path(arm, sc, dn, V, k)
                    if arm in ("real", "S", "C")
                    else out / arm / f"scene{sc}_{dn}_fog{V}_{k}.png"
                )
                for k in (0, 1, 2)
            ]
            q = {}
            if sc in GRU_ROI:
                box = GRU_ROI[sc]
                C = [rd255(GRU_RGB / f"scene{sc}_{dn}_clear_{k}.png") for k in range(10)]
                mk = np.zeros(roi_crop(C[0], box).shape[:2], bool)
                y0, y1, x0, x1 = box
                py, px = (y0 - max(y0 - 60, 0), x0 - max(x0 - 60, 0))
                mk[py : py + (y1 - y0), px : px + (x1 - x0)] = True
                jb = band(roi_crop(np.mean(C, 0), box))
                jb = jb - jb[mk].mean(axis=0)
                Hb = [band(roi_crop(x, box)) for x in X]
                q.update(
                    {
                        "a": float(np.mean([amp_along(h, mk, jb) for h in Hb])),
                        "s_perp": float(
                            np.mean([perp_fluct(Hb[j], Hb[j + 1], mk, jb)[1] for j in range(2)])
                        ),
                        "B": float(np.mean([roi_crop(x, box)[mk].mean() for x in X])),
                    }
                )
            if src.any():
                L = [(x / 255) ** GAMMA for x in X]
                q["R_src"] = float(np.mean([l_[..., 0][src].mean() for l_ in L]))
                q["R_ring"] = float(np.mean([l_[..., 0][ring].mean() for l_ in L]))
                if cm.any():
                    q["R_clip"] = float(np.mean([l_[..., 0][cm].mean() for l_ in L]))
            row[arm] = q
        if "real" in row and "C" in row and ("R_src" in row["C"]):
            gap = row["real"]["R_src"] - row["C"]["R_src"]
            gr = row["real"]["R_ring"] - row["C"]["R_ring"]
            gc = row["real"].get("R_clip", 0) - row["C"].get("R_clip", 0)
            for arm in [a for a in arms if a not in ("real", "S", "C")]:
                row[arm]["src_gap_closed"] = (
                    (row[arm]["R_src"] - row["C"]["R_src"]) / gap if gap else float("nan")
                )
                row[arm]["ring_gap_closed"] = (
                    (row[arm]["R_ring"] - row["C"]["R_ring"]) / gr if gr else float("nan")
                )
                if "R_clip" in row[arm]:
                    row[arm]["clip_gap_closed"] = (
                        (row[arm]["R_clip"] - row["C"]["R_clip"]) / gc if gc else float("nan")
                    )
        rep[f"scene{sc}_{dn}_V{V}"] = row
    return rep


def contact_sheet(out, path):
    rows = []
    cw, ch = (360, 260)
    for sc, V in [(2, 30), (3, 30), (4, 30), (4, 50), (4, 14)]:
        fx = scene_fixed(sc, "night")
        ys, xs = np.nonzero(fx["src"])
        cy, cx = (int(np.median(ys)), int(np.median(xs)))
        bx = (min(max(cx - cw // 2, 0), 1920 - cw), min(max(cy - ch // 2, 0), 1024 - ch))
        arms = (("clear", "real") if V >= 20 else ("clear",)) + ("S", "C") + ARMS
        ims = []
        for a in arms:
            p = (
                GRU_RGB / f"scene{sc}_night_clear_0.png"
                if a == "clear"
                else p04_path(a, sc, "night", V, 0)
                if a in ("real", "S", "C")
                else out / a / f"scene{sc}_night_fog{V}_0.png"
            )
            ims.append((a, Image.open(p).convert("RGB").crop((bx[0], bx[1], bx[0] + cw, bx[1] + ch))))
        rows.append(
            (
                f"scene {sc} night V = {V} m" + (" (extended level, synthetic only)" if V < 20 else ""),
                ims,
            )
        )
    Wd = 6 * (cw + 4) + 4
    Hd = len(rows) * (36 + ch + 6)
    im = Image.new("RGB", (Wd, Hd), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    y = 0
    for title, ims in rows:
        dr.text((6, y + 2), title, fill=(0, 0, 0))
        y += 16
        for j, (a, c) in enumerate(ims):
            dr.text((4 + j * (cw + 4) + 2, y + 2), a, fill=(200, 0, 0))
            im.paste(c, (4 + j * (cw + 4), y + 18))
        y += 20 + ch + 6
    im.save(path)
    return str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["check", "smoke", "full"], required=True)
    ap.add_argument("--prereg", default="")
    a = ap.parse_args()
    t0 = time.time()
    if a.mode == "check":
        raise SystemExit(0 if check() else 1)
    if a.mode == "full":
        prereg_gate(a.prereg)
    out = OUT10 / ("smoke_gruber" if a.mode == "smoke" else "render_gruber")
    out.mkdir(parents=True, exist_ok=True)
    log = {}
    jobs = (
        [(arm, sc, "night", V) for arm in ARMS for sc, V in SMOKE_N]
        + [("H2e", sc, "day", V) for sc, V in SMOKE_D]
        if a.mode == "smoke"
        else [(arm, sc, "night", V) for arm in ARMS for sc in SCENES for V in GRU_EXTRA + GRU_LEVELS]
    )
    ks = (0, 1, 2) if a.mode == "smoke" else tuple(range(10))
    for arm, sc, dn, V in jobs:
        imgs, info = render_cell(arm, sc, dn, V, ks)
        (out / arm).mkdir(parents=True, exist_ok=True)
        for n, b in imgs.items():
            (out / arm / n).write_bytes(b)
        log[f"{arm}|{sc}|{dn}|{V}"] = info
    print(f"Rendered {len(jobs)} settings with {len(ks)} samples each in {time.time() - t0:.0f} s", flush=True)
    (out / "render_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1, default=float))
    if a.mode == "smoke":
        rep = {
            "night": image_quantities(out, SMOKE_N, "night", ("real", "S", "C") + ARMS),
            "day_control": image_quantities(out, SMOKE_D, "day", ("real", "S", "C", "H2e")),
            "contact_sheet": contact_sheet(out, out / "contact_sheet_gruber.png"),
            "render_log": log,
            "H4r_loso_gains": {sc: gain_map(sc)[1] for sc in SCENES},
        }
        dd = {}
        for sc, V in SMOKE_D:
            for k in (0, 1, 2):
                x = rd255(out / "H2e" / f"scene{sc}_day_fog{V}_{k}.png")
                c = rd255(p04_path("C", sc, "day", V, k))
                dd[f"scene{sc}_V{V}_{k}"] = {
                    "max_abs_diff": float(np.abs(x - c).max()),
                    "n_px_diff": int((x != c).any(2).sum()),
                }
        rep["day_control_pixel_diff_vs_C"] = dd
        (out / "smoke_report.json").write_text(
            json.dumps(rep, ensure_ascii=False, indent=1, default=float)
        )
        for key, row in rep["night"].items():
            print(
                key,
                " | ".join(
                    (
                        f"{k_} " + " ".join((f"{m}={v:.3f}" for m, v in q.items()))
                        for k_, q in row.items()
                    )
                ),
            )
        print("Pixel differences between the daylight control and C:", json.dumps(dd))
        print(
            "Leave-one-scene-out gains for H4r:",
            json.dumps(
                {sc: [round(x, 3) for x in v["gain"]] for sc, v in rep["H4r_loso_gains"].items()}
            ),
        )
        print("→", out / "smoke_report.json", f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
