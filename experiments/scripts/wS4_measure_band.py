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
    GRU_LEVELS,
    GRU_ROI,
    GROUPS,
    table,
    night_fog_recs,
    grid,
    clear_grid,
    face_map,
    court_map,
    band,
    perp_fluct,
    amp_along,
    rd255,
    roi_crop,
    box_of,
    fid_of,
    airlight_rehearse,
    median_u8,
)
from PIL import Image as _I

COURT = CER / "court/H0/frames"


def rehearse(T):
    out = {}
    for rec in night_fog_recs(T):
        r = T[rec]
        tw = r["twin"]
        mk_full = court_map(face_map(tw), _I.NEAREST) == 5
        box = box_of(mk_full)
        mk = roi_crop(mk_full, box)
        C = [rd255(COURT / f"{fid_of(tw, ci)}.jpg") for ci in clear_grid(T, tw)]
        HC = [band(roi_crop(x, box)) for x in C]
        jb = band(roi_crop(np.mean(C, 0), box))
        jb = jb - jb[mk].mean(axis=0)
        Fg = [rd255(COURT / f"{fid_of(rec, i)}.jpg") for _, i, _ in grid(T, rec)]
        HF = [band(roi_crop(x, box)) for x in Fg]
        fl = [perp_fluct(HF[k], HF[k + 1], mk, jb) for k in range(len(HF) - 1)]
        cl = [perp_fluct(HC[k], HC[k + 1], mk, jb) for k in range(len(HC) - 1)]
        out[rec] = {
            "group": r["light_group"],
            "mor": r["mor"],
            "dist": r["dist"],
            "mask_px": int(mk.sum()),
            "s_full": float(np.mean([x[0] for x in fl])),
            "s_perp": float(np.mean([x[1] for x in fl])),
            "clear_s_full": float(np.mean([x[0] for x in cl])),
            "clear_s_perp": float(np.mean([x[1] for x in cl])),
            "B": float(np.mean([roi_crop(x, box)[mk].mean() for x in Fg])),
            "a": float(np.mean([amp_along(h, mk, jb) for h in HF])),
        }
    grp = {}
    for g in GROUPS:
        v = [x for x in out.values() if x["group"] == g]
        grp[g] = {
            "a_rule": float(np.median([x["s_perp"] for x in v])),
            "s_perp_range": [float(min((x["s_perp"] for x in v))), float(max((x["s_perp"] for x in v)))],
            "s_full_median": float(np.median([x["s_full"] for x in v])),
            "clear_floor_perp_median": float(np.median([x["clear_s_perp"] for x in v])),
            "n_rec": len(v),
        }
    old = json.load(open(W2 / "rehearse_band.json"))
    for g in GROUPS:
        grp[g]["ledger_raw_scale_s1_median"] = float(
            np.median([old[k]["s1"] for k in out if out[k]["group"] == g and k in old])
        )
    return (out, grp)


def gruber():
    out = {}
    for sc, box in GRU_ROI.items():
        for dn in ("day", "night"):
            C = [rd255(GRU_RGB / f"scene{sc}_{dn}_clear_{k}.png") for k in range(10)]
            mk = np.zeros(roi_crop(C[0], box).shape[:2], bool)
            y0, y1, x0, x1 = box
            py, px = (y0 - max(y0 - 60, 0), x0 - max(x0 - 60, 0))
            mk[py : py + (y1 - y0), px : px + (x1 - x0)] = True
            HC = [band(roi_crop(x, box)) for x in C]
            jb = band(roi_crop(np.mean(C, 0), box))
            jb = jb - jb[mk].mean(axis=0)
            cl = [perp_fluct(HC[k], HC[k + 1], mk, jb) for k in range(9)]
            lv = {}
            for V in GRU_LEVELS:
                Fg = [rd255(GRU_RGB / f"scene{sc}_{dn}_fog{V}_{k}.png") for k in range(10)]
                HF = [band(roi_crop(x, box)) for x in Fg]
                fl = [perp_fluct(HF[k], HF[k + 1], mk, jb) for k in range(9)]
                lv[V] = {
                    "s_full": float(np.mean([x[0] for x in fl])),
                    "s_perp": float(np.mean([x[1] for x in fl])),
                    "B": float(np.mean([roi_crop(x, box)[mk].mean() for x in Fg])),
                    "a": float(np.mean([amp_along(h, mk, jb) for h in HF])),
                }
            out[f"{sc}|{dn}"] = {
                "clear_s_full": float(np.mean([x[0] for x in cl])),
                "clear_s_perp": float(np.mean([x[1] for x in cl])),
                "levels": lv,
            }
    tim = {}
    for dn in ("day", "night"):
        vals = [out[f"{sc}|{dn}"]["levels"][V]["s_perp"] for sc in GRU_ROI for V in GRU_LEVELS]
        tim[dn] = {
            "a_rule": float(np.median(vals)),
            "per_scene_median": {
                sc: float(np.median([out[f"{sc}|{dn}"]["levels"][V]["s_perp"] for V in GRU_LEVELS]))
                for sc in GRU_ROI
            },
            "range": [float(min(vals)), float(max(vals))],
            "clear_floor": {sc: out[f"{sc}|{dn}"]["clear_s_perp"] for sc in GRU_ROI},
        }
    old = json.load(open(W2 / "g8_band_daynight.json"))
    chk = {}
    for key, v in old.items():
        dn, sc = key.split("|")
        mine = out[f"{sc}|{dn}"]["levels"]
        chk[key] = {
            "max_abs_diff_perp": float(
                max((abs(mine[int(row[0])]["s_perp"] - row[2]) for row in v["levels"]))
            ),
            "max_abs_diff_full": float(
                max((abs(mine[int(row[0])]["s_full"] - row[1]) for row in v["levels"]))
            ),
        }
    return (out, tim, chk)


def main():
    t0 = time.time()
    T = table()
    rep = {}
    rr, rg = rehearse(T)
    rep["rehearse_per_rec"] = rr
    rep["rehearse_groups"] = rg
    print("First fog chamber", json.dumps(rg, ensure_ascii=False), f"{time.time() - t0:.0f} s", flush=True)
    A = {}
    for g in GROUPS:
        a, info = airlight_rehearse(g, T)
        A[g] = {"A": a.tolist(), "A_255": (a * 255).tolist(), **info}
        R1 = json.load(open(W2 / "rehearse_R1.json"))["per_rec"]
        A[g]["R1_A_median_range_over_group"] = [
            np.median(np.array([f["A_range"] for f in R1[k]["frames"]]), 0).round(3).tolist()
            for k in night_fog_recs(T)
            if T[k]["light_group"] == g
        ]
        print(
            f"Atmospheric light {g}: {np.round(a, 4).tolist()} (encoded {np.round(a * 255, 1).tolist()}, pixel {info['n_px']})",
            flush=True,
        )
    rep["airlight_rehearse"] = A
    go, gt, chk = gruber()
    rep["gruber_per_cell"] = go
    rep["gruber_times"] = gt
    rep["gruber_check_vs_g8_band_daynight"] = chk
    print(
        "Second fog chamber",
        json.dumps(gt, ensure_ascii=False),
        "\nDifference from previous measurements",
        json.dumps(chk),
        f"{time.time() - t0:.0f} s",
        flush=True,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "band_and_airlight.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=1, default=str)
    )
    print("→", OUT / "band_and_airlight.json")


if __name__ == "__main__":
    main()
