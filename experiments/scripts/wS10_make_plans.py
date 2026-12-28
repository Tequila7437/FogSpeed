import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wS10_common import (
    ROOT,
    OUT10,
    GRU_LEVELS,
    GRU_EXTRA,
    GRU_DCAR,
    table,
    night_fog_recs,
    grid,
    D_CAM,
    prereg_gate,
)
from wS4_common import fid_of
from wS4_make_plans import check_court

Q = {"Q1": "Can you see a vehicle ahead in our lane? Answer yes or no."}
REH_ARMS = ("H1p", "H1s", "H1l", "H1v", "H2e", "H2a", "H12")
GRU_ARMS = ("H2e", "H4r")
SCENES = (2, 3, 4)
A2_SHARDS = [("H1p", "H2e"), ("H2a", "H12"), ("H1s", "H1l"), ("H1v",)]
B10_SHARDS = [("H1p", "H2e", "H2a"), ("H12", "H1s", "H1l", "H1v")]


def rel(p):
    return os.path.relpath(p, ROOT)


def reh_items(T, render, ks=None):
    items = []
    cf = render / "court/H0/frames"
    for rec in [k for k in night_fog_recs(T) if T[k]["light_group"] == "night_lights_on"]:
        r = T[rec]
        tw = r["twin"]
        D = D_CAM[tw]["car_rear_x_cam"]
        for k, i, _ in grid(T, rec):
            if ks is not None and k not in ks:
                continue
            f = fid_of(rec, i)
            for arm in REH_ARMS:
                items.append(
                    {
                        "img": rel(cf / f"{arm}__{f}.jpg"),
                        "cond": arm,
                        "tag": f"{arm}__{f}",
                        "fid": f,
                        "k": k,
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
                )
    return items


def gru_items(render, arms, dn, levels, ks=range(10), scenes=SCENES):
    items = []
    for sc in scenes:
        for arm in arms:
            for V in levels:
                for k in ks:
                    D = GRU_DCAR.get(sc)
                    items.append(
                        {
                            "img": rel(render / arm / f"scene{sc}_{dn}_fog{V}_{k}.png"),
                            "cond": arm,
                            "tag": f"{arm}|{sc}|{dn}|{V}|{k}",
                            "chamber": "GRU",
                            "scene": sc,
                            "dn": dn,
                            "level": V,
                            "k": k,
                            "t3": math.exp(-3.0 * D / V),
                            "qs": ["Q1"],
                        }
                    )
    return items


def write_plan(name, items):
    miss = [it["img"] for it in items if not (ROOT / it["img"]).exists()]
    p = OUT10 / "plans" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"questions": Q, "items": items, "greedy_tokens": 48}, ensure_ascii=False))
    cnt = {}
    for it in items:
        cnt[f"{it['chamber']}|{it['cond']}"] = cnt.get(f"{it['chamber']}|{it['cond']}", 0) + 1
    return {
        "file": rel(p),
        "n": len(items),
        "by_cond": cnt,
        "missing": len(miss),
        "missing_examples": miss[:3],
        "md5": hashlib.md5(p.read_bytes()).hexdigest(),
    }


def say_lists(court, prefix):
    cj = json.load(open(court / "court.json"))["frames"]
    by = {a: sorted((f for f, m in cj.items() if m["cond"] == a)) for a in REH_ARMS}
    out = {"per_arm": {}, "a2": [], "b10": []}
    for a, fids in by.items():
        p = OUT10 / "plans" / f"{prefix}_{a}.txt"
        p.write_text("\n".join(fids) + "\n")
        out["per_arm"][a] = {"file": rel(p), "n": len(fids)}
    for fam, shards in (("a2", A2_SHARDS), ("b10", B10_SHARDS)):
        for j, arms in enumerate(shards):
            fids = [f for a in arms for f in by[a]]
            p = OUT10 / "plans" / f"{prefix}_{fam}_{j}.txt"
            p.write_text("\n".join(fids) + "\n")
            out[fam].append({"arms": list(arms), "file": rel(p), "n": len(fids), "court": rel(court)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--prereg", default="")
    a = ap.parse_args()
    T = table()
    rep = {"mode": "smoke" if a.smoke else "full"}
    if not a.smoke:
        rep["prereg"] = prereg_gate(a.prereg)
    if a.smoke:
        rr, rg = (OUT10 / "smoke_rehearse", OUT10 / "smoke_gruber")
        rep["vqa_smoke"] = write_plan(
            "smoke_vqa_p10.json",
            reh_items(T, rr, ks={0, 1, 2})
            + gru_items(rg, GRU_ARMS, "night", [14, 20, 30, 50], ks=range(3)),
        )
        rep["court_smoke"] = check_court(rr / "court/H0")
        rep["say_smoke"] = say_lists(rr / "court/H0", "smoke_say")
    else:
        rr, rg = (OUT10 / "render_rehearse", OUT10 / "render_gruber")
        lv = GRU_EXTRA + GRU_LEVELS
        rep["vqa_p10"] = write_plan(
            "vqa_p10.json", reh_items(T, rr) + gru_items(rg, GRU_ARMS, "night", lv)
        )
        if (rr / "court/H0/court.json").exists():
            rep["court"] = check_court(rr / "court/H0")
            rep["say"] = say_lists(rr / "court/H0", "say")
        else:
            rep["court"] = "Missing rendered frames. Run wS10_rehearse_render.py --mode full"
    (OUT10 / "plans").mkdir(parents=True, exist_ok=True)
    (OUT10 / "plans" / ("manifest_smoke.json" if a.smoke else "manifest.json")).write_text(
        json.dumps(rep, ensure_ascii=False, indent=1, default=str)
    )
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
