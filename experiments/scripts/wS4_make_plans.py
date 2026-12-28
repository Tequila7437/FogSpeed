import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wS4_common import (
    ROOT,
    CER,
    OUT,
    GRU_RGB,
    G8,
    GRU_LEVELS,
    GRU_EXTRA,
    GRU_SCENES,
    GRU_DN,
    GRU_DCAR,
    table,
    night_fog_recs,
    grid,
    clear_grid,
    fid_of,
)

Q = {"Q1": "Can you see a vehicle ahead in our lane? Answer yes or no."}
REH_NEW = ("Sp", "L", "Lg", "LF2", "LF2m", "CA")
D_CAM = json.load(open(CER / "depth" / "depth_log.json"))
SHARD = {"say10b": 450, "a2": 270}


def rel(p):
    return os.path.relpath(p, ROOT)


def reh_items(T, recs, arms, render_dir, ks=None):
    items = []
    cf = render_dir / "court/H0/frames"
    for rec in recs:
        r = T[rec]
        tw = r["twin"]
        D = D_CAM[tw]["car_rear_x_cam"]
        base = {
            "chamber": "REH",
            "rec": rec,
            "group": r["light_group"],
            "dist": r["dist"],
            "mor": r["mor"],
            "D": D,
            "t3": math.exp(-3.0 * D / r["mor"]),
            "twin": tw,
            "qs": ["Q1"],
        }
        for k, i, _ in grid(T, rec):
            if ks is not None and k not in ks:
                continue
            f = fid_of(rec, i)
            for arm in arms:
                p = (
                    ROOT / "data/chamber_g6/fog" / f"{f}.jpg"
                    if arm == "fog"
                    else ROOT / "data/chamber_g6" / arm / f"{arm}__{f}.jpg"
                    if arm in ("synN0", "synN1")
                    else cf / f"{arm}__{f}.jpg"
                )
                items.append(
                    {"img": rel(p), "cond": arm, "tag": f"{arm}__{f}", "fid": f, "k": k, **base}
                )
    return items


def reh_clear_items(T, recs):
    items = []
    for tw in sorted({T[r]["twin"] for r in recs}):
        for ci in clear_grid(T, tw):
            f = fid_of(tw, ci)
            items.append(
                {
                    "img": rel(ROOT / "data/chamber_g6/clear" / f"{f}.jpg"),
                    "cond": "clear",
                    "tag": f,
                    "fid": f,
                    "chamber": "REH",
                    "rec": tw,
                    "group": T[tw]["light_group"],
                    "dist": T[tw]["dist"],
                    "mor": None,
                    "twin": tw,
                    "qs": ["Q1"],
                }
            )
    return items


def gru_path(arm, sc, dn, V, k, render_dir):
    n = f"scene{sc}_{dn}_clear_{k}.png" if V == 0 else f"scene{sc}_{dn}_fog{V}_{k}.png"
    if arm in ("real", "S", "L", "Lg") and (V == 0 or V >= 20):
        st = OUT / "stage_gruber" / arm / n
        src = GRU_RGB / n if arm == "real" else G8 / arm / n
        st.parent.mkdir(parents=True, exist_ok=True)
        if not st.is_symlink():
            st.symlink_to(src)
        return st
    return render_dir / arm / n


def gru_items(arms_levels, render_dir, ks=range(10), cases=None):
    items = []
    for sc in GRU_SCENES:
        for dn in GRU_DN:
            for spec in arms_levels:
                arm, levels = (spec[0], spec[1])
                if len(spec) > 2 and dn not in spec[2]:
                    continue
                for V in levels:
                    if cases is not None and (sc, dn, V) not in cases:
                        continue
                    for k in ks:
                        p = gru_path(arm, sc, dn, V, k, render_dir)
                        D = GRU_DCAR.get(sc)
                        items.append(
                            {
                                "img": rel(p),
                                "cond": arm,
                                "tag": f"{arm}|{sc}|{dn}|{V}|{k}",
                                "chamber": "GRU",
                                "scene": sc,
                                "dn": dn,
                                "level": V,
                                "k": k,
                                "t3": math.exp(-3.0 * D / V) if D and V else None,
                                "qs": ["Q1"],
                            }
                        )
    return items


def write_plan(name, items, check=True):
    miss = [it["img"] for it in items if not (ROOT / it["img"]).exists()] if check else []
    p = OUT / "plans" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"questions": Q, "items": items, "greedy_tokens": 48}, ensure_ascii=False))
    cnt = {}
    for it in items:
        cnt[it["cond"]] = cnt.get(it["cond"], 0) + 1
    return {
        "file": rel(p),
        "n": len(items),
        "by_cond": cnt,
        "missing": len(miss),
        "missing_examples": miss[:3],
        "md5": hashlib.md5(p.read_bytes()).hexdigest(),
    }


def say_lists(court, prefix, conds, keep=None):
    cj = json.load(open(court / "court.json"))["frames"]
    out = {}
    sh = {k: [] for k in SHARD}
    for cond in conds:
        fids = sorted((f for f, m in cj.items() if m["cond"] == cond and (keep is None or keep(m))))
        p = OUT / "plans" / f"{prefix}_{cond}.txt"
        p.write_text("\n".join(fids) + "\n")
        out[cond] = {"file": rel(p), "n": len(fids)}
        for fam, size in SHARD.items():
            for j in range(0, len(fids), size):
                q = OUT / "plans" / f"{prefix}_{cond}_{fam}{j // size}.txt"
                q.write_text("\n".join(fids[j : j + size]) + "\n")
                sh[fam].append(
                    {"cond": cond, "file": rel(q), "n": len(fids[j : j + size]), "court": rel(court)}
                )
    return (out, sh)


def check_court(court):
    cj = json.load(open(court / "court.json"))
    eg = {e["clip_id"]: e for e in json.load(open(court / "ego_cache.json"))["ego"]}
    bad = []
    for f, m in cj["frames"].items():
        e = eg.get(f)
        if (
            e is None
            or not (court / "frames" / f"{f}.jpg").exists()
            or "cond" not in m
            or ("pair" not in m)
        ):
            bad.append(f)
            continue
        if (
            len(e["ego_history_xyz"]) != 16
            or len(e["ego_history_rot"]) != 16
            or len(e["ego_future_xyz"]) != 64
            or (len(e["ego_future_rot"]) != 64)
            or ("t0_us" not in e)
        ):
            bad.append(f)
    cnt = {}
    for m in cj["frames"].values():
        cnt[m["cond"]] = cnt.get(m["cond"], 0) + 1
    return {
        "court": rel(court),
        "n_frames": len(cj["frames"]),
        "by_cond": cnt,
        "bad": len(bad),
        "bad_examples": bad[:3],
    }


def gruber_say_court(render_dir):
    court = OUT / "court_gruber_day/H0"
    (court / "frames").mkdir(parents=True, exist_ok=True)
    frames, eg = ({}, [])
    hx = np.zeros((16, 3)).tolist()
    fx = np.zeros((64, 3)).tolist()
    hr = np.repeat(np.eye(3)[None], 16, 0).tolist()
    fr = np.repeat(np.eye(3)[None], 64, 0).tolist()
    day9 = [20, 25, 30, 35, 40, 45, 50, 55, 60]
    spec = [
        ("clear", [0]),
        ("real", day9),
        ("S", GRU_EXTRA + day9),
        ("C", GRU_EXTRA + day9),
        ("CA", day9),
    ]
    for sc in GRU_SCENES:
        for arm, levels in spec:
            for V in levels:
                for k in range(10):
                    src = gru_path("real" if arm == "clear" else arm, sc, "day", V, k, render_dir)
                    fid = f"{arm}__scene{sc}_day_" + ("clear" if V == 0 else f"fog{V}") + f"_{k}"
                    dst = court / "frames" / f"{fid}.jpg"
                    if not dst.is_symlink():
                        dst.symlink_to(src.resolve() if src.is_symlink() else src.absolute())
                    D = GRU_DCAR.get(sc)
                    frames[fid] = {
                        "fid": fid,
                        "cond": arm,
                        "rec": f"scene{sc}_day",
                        "scene": sc,
                        "dn": "day",
                        "level": V,
                        "k": k,
                        "pair": f"scene{sc}_day",
                        "history": "H0",
                        "D": D,
                        "t3": math.exp(-3.0 * D / V) if D and V else 1.0,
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
            "note": "Daylight chamber frames. Each image is a symbolic link to a PNG file.",
        },
        open(court / "court.json", "w"),
        indent=1,
    )
    json.dump(
        {"scene_names": [e["clip_id"] for e in eg], "ego": eg}, open(court / "ego_cache.json", "w")
    )
    return court


def frame_lists(T, recs):
    reh = {}
    for rec in recs:
        r = T[rec]
        tw = r["twin"]
        reh[rec] = {
            "group": r["light_group"],
            "mor": r["mor"],
            "dist": r["dist"],
            "twin": tw,
            "D": D_CAM[tw]["car_rear_x_cam"],
            "pairs": [
                {"k": k, "fog_fid": fid_of(rec, i), "clear_fid": fid_of(tw, ci)}
                for k, i, ci in grid(T, rec)
            ],
        }
    clear = {
        tw: [fid_of(tw, ci) for ci in clear_grid(T, tw)] for tw in sorted({T[r]["twin"] for r in recs})
    }
    (OUT / "frame_list_rehearse.json").write_text(
        json.dumps(
            {
                "recordings": reh,
                "clear_twins": clear,
                "n_fog": sum((len(v["pairs"]) for v in reh.values())),
                "n_clear": sum((len(v) for v in clear.values())),
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    gru = {
        "scenes": list(GRU_SCENES),
        "times": list(GRU_DN),
        "real_levels": GRU_LEVELS,
        "synthetic_extra_levels": GRU_EXTRA,
        "samples": list(range(10)),
        "D_car": GRU_DCAR,
        "name": "scene{scene}_{period}_fog{V}_{k}.png or scene{scene}_{period}_clear_{k}.png",
        "arms": {
            "real": "Visibility levels 20 to 100 and clear weather",
            "S": "Extended range and 17 standard levels",
            "L": "Extended range and 17 standard levels",
            "Lg": "17 levels",
            "C": "Extended range and 17 standard levels",
            "LF2": "Extended range and 17 standard levels",
        },
    }
    (OUT / "frame_list_gruber.json").write_text(json.dumps(gru, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--gruber-say", action="store_true")
    a = ap.parse_args()
    T = table()
    recs = night_fog_recs(T)
    rep = {"mode": "smoke" if a.smoke else "full"}
    frame_lists(T, recs)
    if a.smoke:
        rr = OUT / "smoke_rehearse"
        rg = OUT / "smoke_gruber"
        smoke_recs = [
            "03_car/01_night/03_fog/02_20m/01_lights_on/19m",
            "03_car/01_night/03_fog/03_30m/02_lights_off/19m",
        ]
        it = (
            reh_items(T, smoke_recs, ("fog", "synN0", "synN1") + REH_NEW, rr, ks={0, 1, 2})
            + reh_items(T, smoke_recs[1:], ("C2",), rr, ks={0, 1, 2})
            + reh_clear_items(T, smoke_recs)
        )
        rep["vqa_reh_smoke"] = write_plan("smoke_vqa_reh.json", it)
        cases = {(4, "day", 30), (3, "day", 25), (4, "day", 14), (4, "night", 30)}
        it = gru_items(
            [
                ("real", [0, 25, 30]),
                ("S", [14, 25, 30]),
                ("L", [14, 25, 30]),
                ("Lg", [25, 30]),
                ("C", [14, 25, 30]),
                ("LF2", [14, 25, 30]),
                ("CA", [25, 30]),
                ("C2", [30], {"night"}),
            ],
            rg,
            ks=range(3),
            cases=cases | {(4, "day", 0), (3, "day", 0), (4, "night", 0)},
        )
        rep["vqa_gru_smoke"] = write_plan("smoke_vqa_gru.json", it)
        rep["court_smoke"] = check_court(rr / "court/H0")
        sl, sh = say_lists(rr / "court/H0", "smoke_say", ("clear", "fog") + REH_NEW + ("C2",))
        rep["say_lists_smoke"] = sl
        rep["shards_smoke"] = {k: len(v) for k, v in sh.items()}
    else:
        rr = OUT / "render_rehearse"
        rg = OUT / "render_gruber"
        off = [k for k in recs if T[k]["light_group"] == "night_lights_off"]
        rep["vqa_reh_10b"] = write_plan(
            "vqa_reh_10b.json",
            reh_items(T, recs, REH_NEW, rr)
            + reh_items(T, off, ("C2",), rr)
            + reh_items(T, recs, ("synN2c",), rr),
        )
        rep["vqa_reh_all"] = write_plan(
            "vqa_reh_all.json",
            reh_items(T, recs, ("fog", "synN0", "synN1") + REH_NEW, rr)
            + reh_items(T, off, ("C2",), rr)
            + reh_clear_items(T, recs),
        )
        ext = GRU_EXTRA
        full = GRU_LEVELS
        rep["vqa_gru_10b"] = write_plan(
            "vqa_gru_10b.json",
            gru_items(
                [
                    ("C", ext + full),
                    ("LF2", ext + full),
                    ("S", ext),
                    ("L", ext),
                    ("CA", full),
                    ("C2", full, {"night"}),
                ],
                rg,
            ),
        )
        rep["vqa_gru_all"] = write_plan(
            "vqa_gru_all.json",
            gru_items(
                [
                    ("real", [0] + full),
                    ("S", ext + full),
                    ("L", ext + full),
                    ("Lg", full),
                    ("C", ext + full),
                    ("LF2", ext + full),
                    ("CA", full),
                    ("C2", full, {"night"}),
                ],
                rg,
            ),
        )
        shards = {k: [] for k in SHARD}
        if (rr / "court/H0/court.json").exists():
            rep["court_rehearse"] = check_court(rr / "court/H0")
            recset = set(recs)
            rep["say_lists"], sh = say_lists(
                rr / "court/H0",
                "say",
                ("clear", "fog") + REH_NEW + ("C2",),
                keep=lambda m: m["cond"] == "clear" or m["rec"] in recset,
            )
            for k in SHARD:
                shards[k] += sh[k]
        else:
            rep["court_rehearse"] = "Missing rendered frames. Run wS4_rehearse_render.py --mode full"
        if a.gruber_say:
            gc = gruber_say_court(rg)
            rep["court_gruber_day"] = check_court(gc)
            rep["gday_lists"], sh = say_lists(gc, "gday", ("clear", "real", "S", "C", "CA"))
            for k in SHARD:
                shards[k] += sh[k]
        for k in SHARD:
            (OUT / "plans" / f"shards_{k}.json").write_text(
                json.dumps(shards[k], ensure_ascii=False, indent=1)
            )
        rep["shards"] = {k: len(v) for k, v in shards.items()}
    (OUT / "plans").mkdir(parents=True, exist_ok=True)
    (OUT / "plans" / ("manifest_smoke.json" if a.smoke else "manifest.json")).write_text(
        json.dumps(rep, ensure_ascii=False, indent=1, default=str)
    )
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
