import argparse
import io
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wS10_common import (
    OUT10,
    P04,
    CER,
    GAMMA,
    H,
    W,
    F_REH,
    table,
    night_fog_recs,
    grid,
    clear_grid,
    range_map,
    face_map,
    frame_path,
    t_map,
    rd01,
    rd255,
    q8,
    render_reh,
    veil_field_reh_gen,
    glow,
    apsf_point_glow,
    sat_blobs,
    clear_mean,
    points_hall,
    cam_hall,
    D_CAM,
    SAT_REH,
    prereg_gate,
)
from wS4_common import (
    to_court,
    court_map,
    unit_field,
    add_field,
    band,
    perp_fluct,
    amp_along,
    roi_crop,
    box_of,
    fid_of,
    SEED_P04,
)
from wS4_rehearse_render import A_C, GI, write_court

G = "night_lights_on"
ARMS = ("H1p", "H1s", "H1l", "H1v", "H2e", "H2a", "H12")
EV = json.load(open(OUT10 / "evidence.json"))
KR = np.load(OUT10 / "kernels_rehearse.npz")
S_C = float(EV["source_gain_rehearse"]["s_c"])
LAMP_UV = {n: (v["u"], v["v"]) for n, v in EV["lamp_blobs"].items()}
LAMP_P = {n: np.array(p) for n, p in EV["lamp_positions_hall_m"].items()}
R_APSF = int(math.ceil(math.hypot(W, H)))


def seed_of(r, i):
    return [SEED_P04, 1, GI[r["light_group"]], int(r["mor"]), int(r["dist"]), int(i)]


def recs_on(T):
    return [k for k in night_fog_recs(T) if T[k]["light_group"] == G]


_C = {}


def lamp_mask(T, tw):
    key = ("lm", tw)
    if key not in _C:
        M = clear_mean(T, tw)
        out = {}
        for s, u, v, mk in sat_blobs(M, SAT_REH):
            for n, (lu, lv) in LAMP_UV.items():
                if math.hypot(u - lu, v - lv) <= 30:
                    out[n] = out.get(n, np.zeros((H, W), bool)) | mk
        assert set(out) == {"A", "B", "C"}, (tw, sorted(out))
        _C[key] = out
    return _C[key]


def dill_map(T, tw, rule):
    key = ("dill", tw, rule)
    if key not in _C:
        fm = face_map(tw) == 5
        d = np.full((H, W), np.nan)
        Pf = points_hall(tw, fm)
        dist = tw.rsplit("/", 1)[1]
        if rule == "long":
            d[fm] = np.linalg.norm(Pf - cam_hall(), axis=1)
        elif EV["d_ill"][dist][f"{rule}_lamp"] is not None:
            d[fm] = np.linalg.norm(Pf - LAMP_P[EV["d_ill"][dist][f"{rule}_lamp"]], axis=1)
        _C[key] = d
    return _C[key]


def t_ill_map(T, tw, rule, mor):
    d = dill_map(T, tw, rule)
    return np.where(np.isfinite(d), np.exp(-2.996 * np.nan_to_num(d) / mor), 1.0)[:, :, None]


def gain_map(T, tw):
    key = ("gain", tw)
    if key not in _C:
        m = np.zeros((H, W), bool)
        for mk in lamp_mask(T, tw).values():
            m |= mk
        _C[key] = np.where(m, S_C, 1.0)[:, :, None]
    return _C[key]


def glow_field(T, tw, mor, kind, s_c=None, zero=False):
    s_c = S_C if s_c is None else s_c
    key = ("glow", tw, mor, kind, s_c, zero)
    if key not in _C:
        Jm = clear_mean(T, tw) ** GAMMA
        t = t_map(range_map(tw), mor)[:, :, None]
        rng = range_map(tw)
        out = np.zeros((H, W, 3))
        if kind == "e":
            M = np.zeros((H, W), bool)
            for mk in lamp_mask(T, tw).values():
                M |= mk
            K = (
                np.zeros_like(KR[f"MOR{int(mor)}"], dtype=np.float64)
                if zero
                else KR[f"MOR{int(mor)}"].astype(np.float64)
            )
            out = glow(s_c * Jm * (1 - t) * M[:, :, None], K)
        else:
            comps = list(lamp_mask(T, tw).values())
            M = np.zeros((H, W), bool)
            for mk in comps:
                M |= mk
            out = apsf_point_glow(
                s_c * Jm * (1 - t) * M[:, :, None],
                comps,
                [2.996 * float(np.median(rng[mk])) / mor for mk in comps],
                F_REH,
                R_APSF,
                zero,
            )
        _C[key] = out
    return _C[key]


def arm_terms(T, arm, tw, mor):
    if arm == "base":
        return (1.0, 1.0, 0.0)
    if arm in ("H1p", "H1s", "H1l", "H1v"):
        return (
            t_ill_map(
                T, tw, {"H1p": "primary", "H1s": "short", "H1l": "long", "H1v": "inview"}[arm], mor
            ),
            1.0,
            0.0,
        )
    if arm == "H2e":
        return (1.0, gain_map(T, tw), glow_field(T, tw, mor, "e"))
    if arm == "H2a":
        return (1.0, gain_map(T, tw), glow_field(T, tw, mor, "a"))
    if arm == "H12":
        return (t_ill_map(T, tw, "primary", mor), gain_map(T, tw), glow_field(T, tw, mor, "e"))
    if arm == "chk_ones":
        return (np.ones((H, W, 1)), 1.0, 0.0)
    if arm == "chk_zeroglow":
        return (1.0, np.ones((H, W, 1)), glow_field(T, tw, mor, "e", s_c=1.0, zero=True))
    if arm == "chk_zeroglow_a":
        return (1.0, np.ones((H, W, 1)), glow_field(T, tw, mor, "a", s_c=1.0, zero=True))
    raise KeyError(arm)


def veil(T, arm):
    p = OUT10 / f"veil_{arm}.npy"
    if p.exists():
        return np.load(p)
    A = veil_field_reh_gen(G, T, lambda rec, tw, k: arm_terms(T, arm, tw, 10.0))
    np.save(p, A)
    return A


def render_frame(T, rec, k, i, ci, arm, A_lin):
    r = T[rec]
    tw = r["twin"]
    t = t_map(range_map(tw), r["mor"])[:, :, None]
    J = rd01(frame_path(tw, ci))
    ti, gn, gg = arm_terms(T, arm, tw, r["mor"])
    b1 = io.BytesIO()
    Image.fromarray(q8(render_reh(J, t, A_lin, ti, gn, gg))).save(b1, format="JPEG", quality=95)
    b2 = io.BytesIO()
    to_court(Image.open(io.BytesIO(b1.getvalue())).convert("RGB")).save(b2, format="JPEG", quality=95)
    X = np.asarray(Image.open(io.BytesIO(b2.getvalue())).convert("RGB"), np.float64)
    tc = t_map(court_map(range_map(tw)), r["mor"])
    kf = np.sqrt(np.clip(1 - tc**2, 0, 1))
    U = kf * unit_field(seed_of(r, i), X.shape[:2])
    b3 = io.BytesIO()
    Image.fromarray(add_field(X, U, A_C[G])).save(b3, format="JPEG", quality=95)
    return (b3.getvalue(), b1.getvalue())


def check(T):
    rep = {}
    A0 = np.load(P04 / f"veil_rehearse_{G}.npy")
    A1 = veil_field_reh_gen(G, T, lambda rec, tw, k: arm_terms(T, "chk_ones", tw, 10.0))
    rep["veil_t_ill1_equals_CA_veil"] = bool(np.array_equal(A1, A0))
    A2 = veil_field_reh_gen(G, T, lambda rec, tw, k: arm_terms(T, "chk_zeroglow", tw, 10.0))
    rep["veil_zeroglow_equals_CA_veil"] = bool(np.array_equal(A2, A0))
    A3 = veil_field_reh_gen(G, T, lambda rec, tw, k: arm_terms(T, "chk_zeroglow_a", tw, 10.0))
    rep["veil_zeroglow_apsf_equals_CA_veil"] = bool(np.array_equal(A3, A0))
    z = glow(np.random.default_rng(0).random((64, 80, 3)), np.zeros((41, 41)))
    rep["fft_zero_kernel_exact_zero"] = bool(np.all(z == 0.0))
    same1, same2, same3, n = ([], [], [], 0)
    cf = P04 / "render_rehearse/court/H0/frames"
    for rec in recs_on(T):
        for k, i, ci in [x for x in grid(T, rec) if x[0] in (0, 1, 2)]:
            f = fid_of(rec, i)
            ref = (cf / f"CA__{f}.jpg").read_bytes()
            same1.append(render_frame(T, rec, k, i, ci, "chk_ones", A1)[0] == ref)
            same2.append(render_frame(T, rec, k, i, ci, "chk_zeroglow", A2)[0] == ref)
            same3.append(render_frame(T, rec, k, i, ci, "chk_zeroglow_a", A3)[0] == ref)
            n += 1
    rep.update(
        {
            "n_frames": n,
            "H1_path_t_ill1_reproduces_CA_bytes": f"{sum(same1)}/{n}",
            "H2e_path_zero_kernel_reproduces_CA_bytes": f"{sum(same2)}/{n}",
            "H2a_path_zero_kernel_reproduces_CA_bytes": f"{sum(same3)}/{n}",
        }
    )
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    ok = (
        rep["veil_t_ill1_equals_CA_veil"]
        and rep["veil_zeroglow_equals_CA_veil"]
        and rep["veil_zeroglow_apsf_equals_CA_veil"]
        and rep["fft_zero_kernel_exact_zero"]
        and all(same1)
        and all(same2)
        and all(same3)
    )
    (OUT10 / "check_rehearse.json").write_text(
        json.dumps({**rep, "CHECK_OK": bool(ok)}, ensure_ascii=False, indent=1)
    )
    print("CHECK_OK" if ok else "CHECK_FAIL")
    return ok


def image_quantities(T, recs, ks, court):
    p4 = P04 / "render_rehearse/court/H0/frames"
    rep = {}
    for rec in recs:
        r = T[rec]
        tw = r["twin"]
        mkf = court_map(face_map(tw), Image.NEAREST) == 5
        box = box_of(mkf)
        mk = roi_crop(mkf, box)
        C = [rd255(CER / "court/H0/frames" / f"{fid_of(tw, ci)}.jpg") for ci in clear_grid(T, tw)]
        jb = band(roi_crop(np.mean(C, 0), box))
        jb = jb - jb[mk].mean(axis=0)
        fids = [fid_of(rec, i) for k, i, _ in grid(T, rec) if k in ks]
        row = {}
        for arm in ("fog", "Sp", "LF2m", "CA") + ARMS:
            src = (
                (p4 / f"{fid}.jpg" for fid in fids)
                if arm == "fog"
                else (p4 / f"{arm}__{fid}.jpg" for fid in fids)
                if arm in ("Sp", "LF2m", "CA")
                else (court / f"{arm}__{fid}.jpg" for fid in fids)
            )
            X = [rd255(p) for p in src]
            Hb = [band(roi_crop(x, box)) for x in X]
            pf = [perp_fluct(Hb[j], Hb[j + 1], mk, jb) for j in range(len(Hb) - 1)]
            row[arm] = {
                "s_perp": float(np.mean([p[1] for p in pf])),
                "a": float(np.mean([amp_along(h, mk, jb) for h in Hb])),
                "B": float(np.mean([roi_crop(x, box)[mk].mean() for x in X])),
            }
        rep[rec] = {"mor": r["mor"], "dist": r["dist"], "D": D_CAM[tw]["car_rear_x_cam"], **row}
    return rep


def contact_sheet(T, court, path, recs):
    cols = ["clear", "fog", "CA"] + list(ARMS)
    cw, ch = (300, 200)
    rows = []
    p4 = P04 / "render_rehearse/court/H0/frames"
    for rec in recs:
        r = T[rec]
        tw = r["twin"]
        f = fid_of(rec, grid(T, rec)[0][1])
        fc = fid_of(tw, clear_grid(T, tw)[0])
        mk = court_map(face_map(tw), Image.NEAREST) == 5
        y0, y1, x0, x1 = box_of(mk)
        cy, cx = ((y0 + y1) // 2, (x0 + x1) // 2)
        bx = (min(max(cx - cw // 2, 0), 1600 - cw), min(max(cy - ch // 2, 0), 900 - ch))
        srcs = {
            "clear": CER / "court/H0/frames" / f"{fc}.jpg",
            "fog": p4 / f"{f}.jpg",
            "CA": p4 / f"CA__{f}.jpg",
            **{a: court / f"{a}__{f}.jpg" for a in ARMS},
        }
        rows.append(
            (
                f"MOR {r['mor']:.0f} m, target {r['dist']:.0f} m, k=0",
                [
                    Image.open(srcs[c]).convert("RGB").crop((bx[0], bx[1], bx[0] + cw, bx[1] + ch))
                    for c in cols
                ],
                [
                    Image.open(srcs[c]).convert("RGB").resize((cw, int(cw * 900 / 1600)), Image.LANCZOS)
                    for c in cols
                ],
            )
        )
    th = int(cw * 900 / 1600)
    Wd = len(cols) * (cw + 4) + 4
    Hd = len(rows) * (36 + ch + th + 8) + 4
    im = Image.new("RGB", (Wd, Hd), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    y = 0
    for title, crops, thumbs in rows:
        dr.text((6, y + 2), title, fill=(0, 0, 0))
        y += 16
        for j, c in enumerate(cols):
            dr.text((4 + j * (cw + 4) + 2, y + 2), c, fill=(200, 0, 0))
        y += 18
        for j, (a, b) in enumerate(zip(thumbs, crops)):
            im.paste(a, (4 + j * (cw + 4), y))
            im.paste(b, (4 + j * (cw + 4), y + th + 2))
        y += th + ch + 8
    im.save(path)
    return str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["check", "smoke", "full"], required=True)
    ap.add_argument("--prereg", default="")
    a = ap.parse_args()
    t0 = time.time()
    T = table()
    if a.mode == "full":
        prereg_gate(a.prereg)
    recs = recs_on(T)
    assert len(recs) == 12
    if a.mode == "check":
        raise SystemExit(0 if check(T) else 1)
    out = OUT10 / ("smoke_rehearse" if a.mode == "smoke" else "render_rehearse")
    court = out / "court/H0/frames"
    court.mkdir(parents=True, exist_ok=True)
    ks = (0, 1, 2) if a.mode == "smoke" else tuple(range(10))
    VF = {}
    log = {}
    items = []
    for arm in ARMS:
        VF[arm] = veil(T, arm)
        print(f"Atmospheric light field {arm} in {time.time() - t0:.0f} s", flush=True)
    for rec in recs:
        r = T[rec]
        for k, i, ci in [x for x in grid(T, rec) if x[0] in ks]:
            f = fid_of(rec, i)
            for arm in ARMS:
                cb, fb = render_frame(T, rec, k, i, ci, arm, VF[arm])
                (court / f"{arm}__{f}.jpg").write_bytes(cb)
                if a.mode == "full":
                    (out / "full" / arm).mkdir(parents=True, exist_ok=True)
                    (out / "full" / arm / f"{f}.jpg").write_bytes(fb)
                items.append((f"{arm}__{f}", arm, rec, i, r["twin"]))
            log[f] = {
                "rec": rec,
                "k": k,
                "fog_i": i,
                "clear_i": ci,
                "mor": r["mor"],
                "dist": r["dist"],
                "seed": seed_of(r, i),
            }
        print(f"{rec[8:]}: {len(ks)} frames in {len(ARMS)} conditions, {time.time() - t0:.0f} s", flush=True)
    n = write_court(T, items, out)
    cj = json.load(open(out / "court/H0/court.json"))
    cj["note"] = (
        "Additional renderings. The clear, real fog and reference frames are in outputs/p04_prep/render_rehearse/court/H0. The t0_us field is a placeholder."
    )
    (out / "court/H0/court.json").write_text(json.dumps(cj, ensure_ascii=False, indent=1))
    (out / "render_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1))
    print(f"Prepared {n} examples in {time.time() - t0:.0f} s", flush=True)
    if a.mode == "smoke":
        iq = image_quantities(T, recs, ks, court)
        rep = {
            "image_quantities": iq,
            "contact_sheet": contact_sheet(
                T,
                court,
                out / "contact_sheet_rehearse.png",
                [k for k in recs if T[k]["mor"] in (20.0, 50.0)],
            ),
            "s_c": S_C,
            "veil_files": {a_: str(OUT10 / f"veil_{a_}.npy") for a_ in ARMS},
        }
        (out / "smoke_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
        for rec, row in iq.items():
            print(
                rec[8:],
                " | ".join(
                    (
                        f"{k_} a {v['a']:.2f} B {v['B']:.0f}"
                        for k_, v in row.items()
                        if isinstance(v, dict)
                    )
                ),
            )
        print("→", out / "smoke_report.json", f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
