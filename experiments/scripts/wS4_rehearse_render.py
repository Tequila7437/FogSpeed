import argparse
import io
import json
import math
import shutil
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wS4_common import (
    CER,
    OUT,
    GROUPS,
    F2_AMP,
    SEED_P04,
    SRC_H,
    SRC_W,
    table,
    night_fog_recs,
    grid,
    clear_grid,
    range_map,
    face_map,
    frame_path,
    t_map,
    render_S,
    render_L,
    render_Lg,
    q8,
    to_court,
    court_map,
    unit_field,
    add_field,
    band,
    perp_fluct,
    amp_along,
    rd01,
    rd255,
    roi_crop,
    box_of,
    fid_of,
    airlight_rehearse,
    c_band,
    render_LA,
    veil_field_rehearse,
    GAMMA,
    render_L2,
    veil_field_rehearse2,
)

A_RULE = {
    "night_lights_on": np.array([146.0, 141.0, 138.0]) / 255.0,
    "night_lights_off": np.array([34.0, 33.0, 39.0]) / 255.0,
}
A_C = {"night_lights_on": 0.3171, "night_lights_off": 0.3012}
ARMS = ("Sp", "L", "Lg", "LF2", "LF2m", "CA")
GI = {g: i for i, g in enumerate(GROUPS)}
TWO_WAY = {"night_lights_on": False, "night_lights_off": True}
SMOKE = [
    ("03_car/01_night/03_fog/02_20m/01_lights_on/19m", (0, 1, 2)),
    ("03_car/01_night/03_fog/03_30m/02_lights_off/19m", (0, 1, 2)),
]
D_CAM = json.load(open(CER / "depth" / "depth_log.json"))


def seed_of(r, i):
    return [SEED_P04, 1, GI[r["light_group"]], int(r["mor"]), int(r["dist"]), int(i)]


def veil2(group, T):
    p = OUT / f"veil2_rehearse_{group}.npy"
    if p.exists():
        return np.load(p)
    A = veil_field_rehearse2(group, T, two_way=True)
    np.save(p, A)
    return A


def veil(group, T):
    p = OUT / f"veil_rehearse_{group}.npy"
    if p.exists():
        return np.load(p)
    A, _ = veil_field_rehearse(group, T)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(p, A)
    return A


def render_rec(T, rec, ks, out, log, veil_fields=None):
    r = T[rec]
    tw = r["twin"]
    g = r["light_group"]
    A = A_RULE[g]
    rng = range_map(tw)
    t = t_map(rng, r["mor"])[:, :, None]
    tc = t_map(court_map(rng), r["mor"])
    kf = np.sqrt(np.clip(1 - tc**2, 0, 1))
    mkc = court_map(face_map(tw), Image.NEAREST) == 5
    fr = out / "full"
    cf = out / "court/H0/frames"
    for k, i, ci in [x for x in grid(T, rec) if x[0] in ks]:
        f = fid_of(rec, i)
        J = rd01(frame_path(tw, ci))
        F = rd01(frame_path(rec, i))
        Lg, gk = render_Lg(J, t, A, F)
        for arm, E in (("Sp", render_S(J, t, A)), ("L", render_L(J, t, A)), ("Lg", Lg)):
            fp = fr / arm / f"{f}.jpg"
            fp.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(q8(E)).save(fp, quality=95)
            to_court(Image.open(fp).convert("RGB")).save(cf / f"{arm}__{f}.jpg", quality=95)
        XL = rd255(cf / f"L__{f}.jpg")
        U = kf * unit_field(seed_of(r, i), XL.shape[:2])
        for arm, amp in (("LF2", F2_AMP), ("LF2m", A_C[g])):
            Image.fromarray(add_field(XL, U, amp)).save(cf / f"{arm}__{f}.jpg", quality=95)
        Af = veil_fields[g] if veil_fields is not None else None
        if Af is not None:
            fp = fr / "LA" / f"{f}.jpg"
            fp.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(q8(render_LA(J, t, Af))).save(fp, quality=95)
            to_court(Image.open(fp).convert("RGB")).save(cf / f"LA__{f}.jpg", quality=95)
            Image.fromarray(add_field(rd255(cf / f"LA__{f}.jpg"), U, A_C[g])).save(
                cf / f"CA__{f}.jpg", quality=95
            )
        if veil_fields is not None and TWO_WAY[g]:
            fp = fr / "LA2" / f"{f}.jpg"
            fp.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(q8(render_L2(J, t, veil_fields["two", g], t))).save(fp, quality=95)
            to_court(Image.open(fp).convert("RGB")).save(cf / f"LA2__{f}.jpg", quality=95)
            Image.fromarray(add_field(rd255(cf / f"LA2__{f}.jpg"), U, A_C[g])).save(
                cf / f"C2__{f}.jpg", quality=95
            )
        bstd = float(band(U[:, :, None])[mkc].std())
        log[f] = {
            "rec": rec,
            "k": k,
            "fog_i": i,
            "clear_i": ci,
            "group": g,
            "mor": r["mor"],
            "dist": r["dist"],
            "D": D_CAM[tw]["car_rear_x_cam"],
            "t3": math.exp(-3.0 * D_CAM[tw]["car_rear_x_cam"] / r["mor"]),
            "Lg_gain": gk,
            "seed": seed_of(r, i),
            "unit_band_std_at_target": bstd,
            "added_band_std_at_target": {
                "LF2": F2_AMP * bstd,
                "LF2m": A_C[g] * bstd,
                "CA": A_C[g] * bstd,
            },
            "sqrt1mt2_at_target": float(kf[mkc].mean()),
        }


def write_court(T, items, out):
    d = out / "court/H0"
    th = np.arange(-15, 1) * 0.1
    tf = np.arange(1, 65) * 0.1
    hx = np.zeros((16, 3)).tolist()
    fx = np.zeros((64, 3)).tolist()
    hr = np.repeat(np.eye(3)[None], 16, 0).tolist()
    fr = np.repeat(np.eye(3)[None], 64, 0).tolist()
    frames, eg = ({}, [])
    for fid, cond, rec, i, tw in items:
        r = T[rec]
        D = D_CAM[tw]["car_rear_x_cam"]
        mor = r["mor"]
        frames[fid] = {
            "fid": fid,
            "cond": cond,
            "rec": rec,
            "frame": int(i),
            "light_group": r["light_group"],
            "dist": r["dist"],
            "mor": mor,
            "twin": tw,
            "pair": tw,
            "history": "H0",
            "D": D,
            "t3": math.exp(-3.0 * D / mor) if mor else 1.0,
        }
        eg.append(
            {
                "clip_id": fid,
                "t0_us": 1700000000000000,
                "ego_history_xyz": hx,
                "ego_history_rot": hr,
                "ego_future_xyz": fx,
                "ego_future_rot": fr,
            }
        )
    json.dump(
        {
            "frames": frames,
            "hist_n": 16,
            "fut_n": 64,
            "step_s": 0.1,
            "history": "H0",
            "v_mps": 0.0,
            "note": "Chamber renderings. The t0_us field is a placeholder.",
        },
        open(d / "court.json", "w"),
        indent=1,
    )
    json.dump({"scene_names": [e["clip_id"] for e in eg], "ego": eg}, open(d / "ego_cache.json", "w"))
    return len(frames)


def copy_real(T, recs, out, ks=None):
    cf = out / "court/H0/frames"
    src = CER / "court/H0/frames"
    items = []
    twins = sorted({T[r]["twin"] for r in recs})
    for rec in recs:
        for k, i, _ in grid(T, rec):
            if ks is None or k in ks:
                f = fid_of(rec, i)
                shutil.copyfile(src / f"{f}.jpg", cf / f"{f}.jpg")
                items.append((f, "fog", rec, i, T[rec]["twin"]))
    for tw in twins:
        for ci in clear_grid(T, tw):
            f = fid_of(tw, ci)
            shutil.copyfile(src / f"{f}.jpg", cf / f"{f}.jpg")
            items.append((f, "clear", tw, ci, tw))
    return items


def fluct_report(T, recs, out, ks):
    cf = out / "court/H0/frames"
    rep = {}
    for rec in recs:
        r = T[rec]
        tw = r["twin"]
        mkf = court_map(face_map(tw), Image.NEAREST) == 5
        box = box_of(mkf)
        mk = roi_crop(mkf, box)
        C = [rd255(cf / f"{fid_of(tw, ci)}.jpg") for ci in clear_grid(T, tw)]
        jb = band(roi_crop(np.mean(C, 0), box))
        jb = jb - jb[mk].mean(axis=0)
        fids = [fid_of(rec, i) for k, i, _ in grid(T, rec) if k in ks]
        row = {}
        for arm in ("fog",) + ARMS + (("C2",) if TWO_WAY[r["light_group"]] else ()):
            X = [rd255(cf / (f"{f}.jpg" if arm == "fog" else f"{arm}__{f}.jpg")) for f in fids]
            H = [band(roi_crop(x, box)) for x in X]
            pf = [perp_fluct(H[j], H[j + 1], mk, jb) for j in range(len(H) - 1)]
            row[arm] = {
                "s_perp": float(np.mean([p[1] for p in pf])),
                "s_full": float(np.mean([p[0] for p in pf])),
                "a": float(np.mean([amp_along(h, mk, jb) for h in H])),
                "B": float(np.mean([roi_crop(x, box)[mk].mean() for x in X])),
            }
        H = [band(roi_crop(x, box)) for x in C]
        row["clear"] = {
            "s_perp": float(np.mean([perp_fluct(H[j], H[j + 1], mk, jb)[1] for j in range(len(H) - 1)]))
        }
        rep[rec] = row
    return rep


def veil_check(T):
    rep = {}
    sm = OUT / "smoke_rehearse/court/H0/frames"
    same = []
    for g in GROUPS:
        A = veil(g, T)
        Ae = A ** (1 / GAMMA)
        recs = [k for k in night_fog_recs(T) if T[k]["light_group"] == g]
        tw0 = T[recs[0]]["twin"]
        far = range_map(tw0) >= 20.0
        row = {
            "far_median_255": (np.median(Ae[far], axis=0) * 255).round(2).tolist(),
            "uniform_rule_255": (A_RULE[g] * 255).tolist(),
            "field_p5_p50_p95_255": np.percentile(Ae.mean(2) * 255, [5, 50, 95]).round(1).tolist(),
        }
        tgt = []
        for rec in recs:
            tw = T[rec]["twin"]
            mkf = court_map(face_map(tw), Image.NEAREST) == 5
            box = box_of(mkf)
            mk = roi_crop(mkf, box)
            V = rd255_arr(to_court(Image.fromarray(q8(Ae))))
            C = [rd255(CER / "court/H0/frames" / f"{fid_of(tw, ci)}.jpg") for ci in clear_grid(T, tw)]
            jb = band(roi_crop(np.mean(C, 0), box))
            jb = jb - jb[mk].mean(axis=0)
            hv = band(roi_crop(V, box))
            hv = hv - hv[mk].mean(axis=0)
            tgt.append((float(hv[mk].std()), abs(amp_along(band(roi_crop(V, box)), mk, jb))))
        row["veil_only_band_std_at_target_max"] = max((x[0] for x in tgt))
        row["veil_only_amp_along_target_max"] = max((x[1] for x in tgt))
        rep[g] = row
    for rec, ks in SMOKE:
        r = T[rec]
        g = r["light_group"]
        tw = r["twin"]
        rng = range_map(tw)
        t = t_map(rng, r["mor"])[:, :, None]
        tc = t_map(court_map(rng), r["mor"])
        kf = np.sqrt(np.clip(1 - tc**2, 0, 1))
        Aconst = np.broadcast_to(
            (np.clip(A_RULE[g], 0, None) ** GAMMA).astype(np.float64), (SRC_H, SRC_W, 3)
        )
        for k, i, ci in [x for x in grid(T, rec) if x[0] in ks]:
            f = fid_of(rec, i)
            J = rd01(frame_path(tw, ci))
            b1 = io.BytesIO()
            Image.fromarray(q8(render_LA(J, t, Aconst))).save(b1, format="JPEG", quality=95)
            b2 = io.BytesIO()
            to_court(Image.open(io.BytesIO(b1.getvalue())).convert("RGB")).save(
                b2, format="JPEG", quality=95
            )
            X = np.asarray(Image.open(io.BytesIO(b2.getvalue())).convert("RGB"), np.float64)
            U = kf * unit_field(seed_of(r, i), X.shape[:2])
            b3 = io.BytesIO()
            Image.fromarray(add_field(X, U, A_C[g])).save(b3, format="JPEG", quality=95)
            same.append(b3.getvalue() == (sm / f"LF2m__{f}.jpg").read_bytes())
    rep["uniform_field_reproduces_LF2m"] = bool(same) and all(same)
    rep["n_compared"] = len(same)
    same2 = []
    g = "night_lights_off"
    A1 = veil_field_rehearse2(g, T, two_way=False)
    rep["veil2_t_ill1_equals_CA_veil"] = bool(np.array_equal(A1, veil(g, T)))
    for rec, ks in SMOKE:
        r = T[rec]
        if r["light_group"] != g:
            continue
        tw = r["twin"]
        rng = range_map(tw)
        t = t_map(rng, r["mor"])[:, :, None]
        tc = t_map(court_map(rng), r["mor"])
        kf = np.sqrt(np.clip(1 - tc**2, 0, 1))
        for k, i, ci in [x for x in grid(T, rec) if x[0] in ks]:
            f = fid_of(rec, i)
            J = rd01(frame_path(tw, ci))
            b1 = io.BytesIO()
            Image.fromarray(q8(render_L2(J, t, A1, 1.0))).save(b1, format="JPEG", quality=95)
            b2 = io.BytesIO()
            to_court(Image.open(io.BytesIO(b1.getvalue())).convert("RGB")).save(
                b2, format="JPEG", quality=95
            )
            X = np.asarray(Image.open(io.BytesIO(b2.getvalue())).convert("RGB"), np.float64)
            U = kf * unit_field(seed_of(r, i), X.shape[:2])
            b3 = io.BytesIO()
            Image.fromarray(add_field(X, U, A_C[g])).save(b3, format="JPEG", quality=95)
            same2.append(b3.getvalue() == (sm / f"CA__{f}.jpg").read_bytes())
    rep["C2_t_ill1_reproduces_CA"] = bool(same2) and all(same2)
    rep["n_compared_C2"] = len(same2)
    return rep


def rd255_arr(img):
    return np.asarray(img.convert("RGB"), np.float64)


def contact_sheet(T, out, path):
    cols = ["clear", "fog", "synN0", "Sp", "L", "Lg", "LF2", "LF2m", "CA", "C2"]
    tw_, th_ = (360, 203)
    cw, ch = (360, 240)
    pad = 18
    rows = []
    for rec, ks in SMOKE:
        r = T[rec]
        tw = r["twin"]
        f = fid_of(rec, grid(T, rec)[0][1])
        fc = fid_of(tw, clear_grid(T, tw)[0])
        mk = court_map(face_map(tw), Image.NEAREST) == 5
        y0, y1, x0, x1 = box_of(mk)
        cy, cx = ((y0 + y1) // 2, (x0 + x1) // 2)
        bx = (max(cx - 180, 0), max(cy - 120, 0))
        bx = (min(bx[0], 1600 - 360), min(bx[1], 900 - 240))
        srcs = {
            "clear": out / "court/H0/frames" / f"{fc}.jpg",
            "fog": out / "court/H0/frames" / f"{f}.jpg",
            "synN0": CER / "court_g4/H0/frames" / f"synN0__{f}.jpg",
        }
        for a in ARMS:
            srcs[a] = out / "court/H0/frames" / f"{a}__{f}.jpg"
        srcs["C2"] = (
            out / "court/H0/frames" / (f"C2__{f}.jpg" if TWO_WAY[r["light_group"]] else f"CA__{f}.jpg")
        )
        thumbs = [Image.open(srcs[c]).convert("RGB").resize((tw_, th_), Image.LANCZOS) for c in cols]
        crops = [
            Image.open(srcs[c]).convert("RGB").crop((bx[0], bx[1], bx[0] + cw, bx[1] + ch)) for c in cols
        ]
        rows.append(
            (
                f"{r['light_group']}  MOR {r['mor']:.0f} m  target {r['dist']:.0f} m  t3={math.exp(-3 * D_CAM[tw]['car_rear_x_cam'] / r['mor']):.3f}  frame k=0",
                thumbs,
                crops,
            )
        )
    Wd = len(cols) * (cw + 4) + 4
    Hd = sum((pad * 2 + th_ + ch + 8 for _ in rows)) + pad
    im = Image.new("RGB", (Wd, Hd), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    y = 0
    for title, thumbs, crops in rows:
        dr.text((6, y + 2), title, fill=(0, 0, 0))
        y += pad
        for j, c in enumerate(cols):
            dr.text((4 + j * (cw + 4) + 2, y + 2), c, fill=(200, 0, 0))
        y += pad
        for j, (a, b) in enumerate(zip(thumbs, crops)):
            im.paste(a, (4 + j * (cw + 4), y))
            im.paste(b, (4 + j * (cw + 4), y + th_ + 4))
        y += th_ + ch + 8
    im.save(path)
    return str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["check", "smoke", "full"], required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    t0 = time.time()
    T = table()
    recs = night_fog_recs(T)
    assert len(recs) == 24, len(recs)
    if a.mode == "check":
        rep = {}
        for g in GROUPS:
            A, info = airlight_rehearse(g, T)
            rep[g] = {
                "A_recomputed_255": (A * 255).tolist(),
                "A_fixed_255": (A_RULE[g] * 255).tolist(),
                "A_same": bool(np.allclose(A, A_RULE[g], atol=1e-12)),
            }
        bj = {
            g: {
                "a_rule": json.load(open(OUT / "amp_check/amp_achromatic.json"))["summary"][f"REH|{g}"][
                    "achro_median"
                ]
            }
            for g in GROUPS
        }
        for g in GROUPS:
            rep[g]["a_measured"] = bj[g]["a_rule"]
            rep[g]["a_fixed"] = A_C[g]
            rep[g]["a_same_4dp"] = abs(bj[g]["a_rule"] - A_C[g]) < 5e-05
        rep["c_band"] = c_band()
        rep["veil"] = veil_check(T)
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        assert (
            all((rep[g]["A_same"] and rep[g]["a_same_4dp"] for g in GROUPS))
            and rep["veil"]["uniform_field_reproduces_LF2m"]
            and rep["veil"]["C2_t_ill1_reproduces_CA"]
            and rep["veil"]["veil2_t_ill1_equals_CA_veil"]
        )
        print("CHECK_OK")
        return
    out = Path(a.out) if a.out else OUT / ("smoke_rehearse" if a.mode == "smoke" else "render_rehearse")
    (out / "court/H0/frames").mkdir(parents=True, exist_ok=True)
    log = {}
    todo = SMOKE if a.mode == "smoke" else [(rec, tuple(range(10))) for rec in recs]
    VF = {g: veil(g, T) for g in GROUPS}
    VF.update({("two", g): veil2(g, T) for g in GROUPS if TWO_WAY[g]})
    for rec, ks in todo:
        render_rec(T, rec, ks, out, log, VF)
        print(f"{rec[8:]}: {len(ks)} frames in {time.time() - t0:.0f} s", flush=True)
    sel = [rec for rec, _ in todo]
    items = copy_real(T, sel, out, None if a.mode == "full" else set(todo[0][1]))
    for f, m in log.items():
        for arm in ARMS + (("C2",) if TWO_WAY[m["group"]] else ()):
            items.append((f"{arm}__{f}", arm, m["rec"], m["fog_i"], T[m["rec"]]["twin"]))
    if a.mode == "full":
        for rec in recs:
            for _, i, _ in grid(T, rec):
                f = fid_of(rec, i)
                to_court(Image.open(CER / "synth_N2" / f"{f}.jpg").convert("RGB")).save(
                    out / "court/H0/frames" / f"synN2c__{f}.jpg", quality=95
                )
                items.append((f"synN2c__{f}", "synN2c", rec, i, T[rec]["twin"]))
    n = write_court(T, items, out)
    (out / "render_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1))
    print(f"Prepared {n} examples in {time.time() - t0:.0f} s", flush=True)
    if a.mode == "smoke":
        fl = fluct_report(T, sel, out, set(todo[0][1]))
        added = {
            arm: {
                g: float(
                    np.median(
                        [m["added_band_std_at_target"][arm] for m in log.values() if m["group"] == g]
                    )
                )
                for g in GROUPS
            }
            for arm in ("LF2", "LF2m", "CA")
        }
        rep = {
            "fluct_at_target": fl,
            "added_band_std_at_target": added,
            "log": log,
            "contact_sheet": contact_sheet(T, out, out / "contact_sheet_rehearse.png"),
        }
        (out / "smoke_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
        for rec, row in fl.items():
            print(rec[8:], " | ".join((f"{k} {v['s_perp']:.2f}" for k, v in row.items())))
        print("Median band-limited standard deviation of the added noise at the target:", json.dumps(added))
        print("→", out / "smoke_report.json")


if __name__ == "__main__":
    main()
