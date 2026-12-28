import argparse
import io
import json
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wS4_common import (
    OUT,
    W2,
    GRU_RGB,
    GRU_DEP,
    G8,
    GAMMA,
    GRU_LEVELS,
    GRU_EXTRA,
    GRU_SCENES,
    GRU_DN,
    GRU_ROI,
    F2_AMP,
    SEED_P04,
    rd01,
    rd255,
    q8,
    lin_L,
    unit_field,
    add_field,
    band,
    perp_fluct,
    amp_along,
    roi_crop,
    veil_gruber,
    veil_gruber2,
    emitter_mask_gruber,
)

A_C = {"day": 1.0756, "night": 0.4949}
DN_I = {"day": 0, "night": 1}
EM = {}
SMOKE = [(4, "day", 30), (3, "day", 25), (4, "day", 14), (4, "night", 30)]


def airlight_g8(sc, dn, d):
    far = d >= 20.0
    return np.median(
        np.concatenate([rd01(GRU_RGB / f"scene{sc}_{dn}_fog20_{k}.png")[far] for k in range(10)]), 0
    )


def cell(sc, dn, levels, ks, out, log):
    d = np.load(GRU_DEP / f"scene{sc}.npz")["arr_0"].astype(np.float64)
    A = airlight_g8(sc, dn, d)
    a = A_C[dn]
    for V in levels:
        t = np.exp(-2.996 * d / V)
        kf = np.sqrt(np.clip(1 - t**2, 0, 1))
        ext = V < 20
        for k in ks:
            name = f"scene{sc}_{dn}_fog{V}_{k}.png"
            if ext:
                J = rd01(GRU_RGB / f"scene{sc}_{dn}_clear_{k}.png")
                S = np.clip(J * t[:, :, None] + A * (1 - t[:, :, None]), 0, 1)
                L = lin_L(J, t[:, :, None], A)
                XL = q8(np.clip(L, 0, 1) ** (1 / GAMMA))
                for fam, I in (("S", q8(S)), ("L", XL)):
                    (out / fam).mkdir(parents=True, exist_ok=True)
                    Image.fromarray(I).save(out / fam / name)
                XL = XL.astype(np.float64)
            else:
                XL = rd255(G8 / "L" / name)
            U = kf * unit_field([SEED_P04, 2, sc, DN_I[dn], int(V), int(k)], XL.shape[:2])
            for fam, amp in (("C", a), ("LF2", F2_AMP)):
                (out / fam).mkdir(parents=True, exist_ok=True)
                Image.fromarray(add_field(XL, U, amp)).save(out / fam / name)
            if not ext:
                J = rd01(GRU_RGB / f"scene{sc}_{dn}_clear_{k}.png")
                F = rd01(GRU_RGB / name)
                S1, B = veil_gruber(J, F, d, V, 1.0)
                XA = q8(np.clip(S1 + B, 0, 1) ** (1 / GAMMA)).astype(np.float64)
                (out / "CA").mkdir(parents=True, exist_ok=True)
                Image.fromarray(add_field(XA, U, a)).save(out / "CA" / name)
                if dn == "night":
                    if sc not in EM:
                        EM[sc] = emitter_mask_gruber(sc, dn)
                    t_ill = np.where(EM[sc], 1.0, t)[:, :, None]
                    S2, B2 = veil_gruber2(J, F, d, V, t_ill)
                    X2 = q8(np.clip(S2 + B2, 0, 1) ** (1 / GAMMA)).astype(np.float64)
                    (out / "C2").mkdir(parents=True, exist_ok=True)
                    Image.fromarray(add_field(X2, U, a)).save(out / "C2" / name)
            if sc in GRU_ROI:
                y0, y1, x0, x1 = GRU_ROI[sc]
                ub = band(U[:, :, None])[y0:y1, x0:x1].std()
                log[name] = {
                    "unit_band_std_at_target": float(ub),
                    "added_band_std_at_target": {
                        "C": float(a * ub),
                        "LF2": float(F2_AMP * ub),
                        "CA": None if ext else float(a * ub),
                    },
                    "A": A.tolist(),
                    "extended": ext,
                }
    return A


def arm_path(arm, sc, dn, V, k, out):
    n = f"scene{sc}_{dn}_fog{V}_{k}.png"
    if arm == "real":
        return GRU_RGB / n
    if arm in ("S", "L", "Lg", "Sv") and V >= 20:
        return G8 / arm / n
    return out / arm / n


def fluct_report(out, cases):
    rep = {}
    for sc, dn, V in cases:
        box = GRU_ROI[sc]
        C = [rd255(GRU_RGB / f"scene{sc}_{dn}_clear_{k}.png") for k in range(10)]
        mk = np.zeros(roi_crop(C[0], box).shape[:2], bool)
        y0, y1, x0, x1 = box
        py, px = (y0 - max(y0 - 60, 0), x0 - max(x0 - 60, 0))
        mk[py : py + (y1 - y0), px : px + (x1 - x0)] = True
        jb = band(roi_crop(np.mean(C, 0), box))
        jb = jb - jb[mk].mean(axis=0)
        row = {}
        for arm in (
            ("real", "S", "L", "Lg", "C", "LF2", "CA", "Sv") + (("C2",) if dn == "night" else ())
            if V >= 20
            else ("S", "L", "C", "LF2")
        ):
            X = [rd255(arm_path(arm, sc, dn, V, k, out)) for k in range(3)]
            H = [band(roi_crop(x, box)) for x in X]
            pf = [perp_fluct(H[j], H[j + 1], mk, jb) for j in range(2)]
            row[arm] = {
                "s_perp": float(np.mean([p[1] for p in pf])),
                "a": float(np.mean([amp_along(h, mk, jb) for h in H])),
                "B": float(np.mean([roi_crop(x, box)[mk].mean() for x in X])),
            }
        rep[f"scene{sc}_{dn}_V{V}"] = row
    return rep


def contact_sheet(out, path):
    rows = []
    cw, ch = (400, 300)
    tw_, th_ = (400, 213)
    for sc, dn, V in SMOKE:
        arms = (
            ("clear", "real", "S", "L", "Lg", "C", "LF2", "Sv", "CA", "C2")
            if V >= 20
            else ("clear", "S", "L", "C", "LF2")
        )
        y0, y1, x0, x1 = GRU_ROI[sc]
        cy, cx = ((y0 + y1) // 2, (x0 + x1) // 2)
        bx = (min(max(cx - cw // 2, 0), 1920 - cw), min(max(cy - ch // 2, 0), 1024 - ch))
        ims = []
        for a in arms:
            p = (
                GRU_RGB / f"scene{sc}_{dn}_clear_0.png"
                if a == "clear"
                else arm_path("CA" if a == "C2" and dn == "day" else a, sc, dn, V, 0, out)
            )
            im = Image.open(p).convert("RGB")
            ims.append(
                (
                    a,
                    im.resize((tw_, th_), Image.LANCZOS),
                    im.crop((bx[0], bx[1], bx[0] + cw, bx[1] + ch)),
                )
            )
        rows.append(
            (
                f"scene {sc} {dn}  V = {V} m  (extended level, synthetic only)"
                if V < 20
                else f"scene {sc} {dn}  V = {V} m",
                ims,
            )
        )
    ncol = 10
    Wd = ncol * (cw + 4) + 4
    Hd = sum((36 + th_ + ch + 8 for _ in rows)) + 10
    im = Image.new("RGB", (Wd, Hd), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    y = 0
    for title, ims in rows:
        dr.text((6, y + 2), title, fill=(0, 0, 0))
        y += 18
        for j, (a, th, cr) in enumerate(ims):
            dr.text((4 + j * (cw + 4) + 2, y + 2), a, fill=(200, 0, 0))
            im.paste(th, (4 + j * (cw + 4), y + 16))
            im.paste(cr, (4 + j * (cw + 4), y + 16 + th_ + 4))
        y += 18 + th_ + ch + 8
    im.save(path)
    return str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["check", "smoke", "full"], required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    t0 = time.time()
    if a.mode == "check":
        g8A = json.load(open(W2 / "g8_build.json"))["A"]
        bj = {
            dn: {
                "a_rule": json.load(open(OUT / "amp_check/amp_achromatic.json"))["summary"][f"GRU|{dn}"][
                    "achro_median"
                ]
            }
            for dn in GRU_DN
        }
        rep = {}
        for sc in GRU_SCENES:
            for dn in GRU_DN:
                A = airlight_g8(sc, dn, np.load(GRU_DEP / f"scene{sc}.npz")["arr_0"].astype(np.float64))
                rep[f"A|{sc}|{dn}"] = A.round(4).tolist() == g8A[f"{sc}|{dn}"]
        for dn in GRU_DN:
            rep[f"a|{dn}"] = abs(bj[dn]["a_rule"] - A_C[dn]) < 5e-05
        fit = json.load(open(W2 / "g8b_fit.json"))
        for sc, dn, V in ((4, "day", 30), (3, "night", 25)):
            d = np.load(GRU_DEP / f"scene{sc}.npz")["arr_0"].astype(np.float64)
            g = float(fit[f"{sc}|{dn}|{V}"]["g|2.2"])
            for k in (0, 1, 2):
                n = f"scene{sc}_{dn}_fog{V}_{k}.png"
                S, B = veil_gruber(
                    rd01(GRU_RGB / f"scene{sc}_{dn}_clear_{k}.png"), rd01(GRU_RGB / n), d, V, g
                )
                rep[f"Sv|{n}"] = bool(
                    (
                        q8(np.clip(S + B, 0, 1) ** (1 / GAMMA))
                        == np.asarray(Image.open(G8 / "Sv" / n).convert("RGB"))
                    ).all()
                )
        sm = OUT / "smoke_gruber"
        sc, dn, V = (4, "night", 30)
        d = np.load(GRU_DEP / f"scene{sc}.npz")["arr_0"].astype(np.float64)
        kf = np.sqrt(np.clip(1 - np.exp(-2.996 * d / V) ** 2, 0, 1))
        for k in (0, 1, 2):
            n = f"scene{sc}_{dn}_fog{V}_{k}.png"
            J = rd01(GRU_RGB / f"scene{sc}_{dn}_clear_{k}.png")
            F = rd01(GRU_RGB / n)
            S2, B2 = veil_gruber2(J, F, d, V, 1.0)
            U = kf * unit_field([SEED_P04, 2, sc, DN_I[dn], int(V), int(k)], J.shape[:2])
            X = add_field(q8(np.clip(S2 + B2, 0, 1) ** (1 / GAMMA)).astype(np.float64), U, A_C[dn])
            buf = io.BytesIO()
            Image.fromarray(X).save(buf, format="PNG")
            rep[f"C2_t_ill1_eq_CA|{n}"] = buf.getvalue() == (sm / "CA" / n).read_bytes()
        print(json.dumps(rep))
        assert all(rep.values())
        print("CHECK_OK")
        return
    out = Path(a.out) if a.out else OUT / ("smoke_gruber" if a.mode == "smoke" else "render_gruber")
    out.mkdir(parents=True, exist_ok=True)
    log = {}
    if a.mode == "smoke":
        for sc, dn, V in SMOKE:
            cell(sc, dn, [V], (0, 1, 2), out, log)
        fl = fluct_report(out, SMOKE)
        rep = {
            "fluct_at_target": fl,
            "log": log,
            "contact_sheet": contact_sheet(out, out / "contact_sheet_gruber.png"),
            "veil_only_at_target": {},
        }
        for sc, dn, V in [c for c in SMOKE if c[2] >= 20]:
            box = GRU_ROI[sc]
            d = np.load(GRU_DEP / f"scene{sc}.npz")["arr_0"].astype(np.float64)
            C = [rd255(GRU_RGB / f"scene{sc}_{dn}_clear_{k}.png") for k in range(10)]
            mk = np.zeros(roi_crop(C[0], box).shape[:2], bool)
            y0, y1, x0, x1 = box
            py, px = (y0 - max(y0 - 60, 0), x0 - max(x0 - 60, 0))
            mk[py : py + (y1 - y0), px : px + (x1 - x0)] = True
            jb = band(roi_crop(np.mean(C, 0), box))
            jb = jb - jb[mk].mean(axis=0)
            vals = []
            for k in range(3):
                _, B = veil_gruber(
                    rd01(GRU_RGB / f"scene{sc}_{dn}_clear_{k}.png"),
                    rd01(GRU_RGB / f"scene{sc}_{dn}_fog{V}_{k}.png"),
                    d,
                    V,
                    1.0,
                )
                hv = band(roi_crop(q8(np.clip(B, 0, 1) ** (1 / GAMMA)).astype(np.float64), box))
                vals.append((float((hv - hv[mk].mean(axis=0))[mk].std()), abs(amp_along(hv, mk, jb))))
            rep["veil_only_at_target"][f"scene{sc}_{dn}_V{V}"] = {
                "band_std_max": max((v[0] for v in vals)),
                "amp_along_max": max((v[1] for v in vals)),
            }
        (out / "smoke_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
        for k, row in fl.items():
            print(k, " | ".join((f"{arm} {v['s_perp']:.2f}" for arm, v in row.items())))
        print(
            "Band-limited standard deviation of the added noise at the target:",
            {k: v["added_band_std_at_target"] for k, v in log.items()},
        )
        print("Fog field in the vehicle box:", rep["veil_only_at_target"])
        print("→", out / "smoke_report.json", f"{time.time() - t0:.0f} s")
        return
    for sc in GRU_SCENES:
        for dn in GRU_DN:
            cell(sc, dn, GRU_EXTRA + GRU_LEVELS, range(10), out, log)
            print(f"scene{sc} {dn} finished in {time.time() - t0:.0f} s", flush=True)
    (out / "render_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1))
    print("→", out, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
