import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "outputs/w2"
sys.path.insert(0, str(ROOT / "scripts"))
import wP_por_probe as P
import wP_fog2 as F
from wP_g5_nusc_amp import amp, PAD

LEVELS = (0.4, 0.2, 0.1, 0.05, 0.025, 0.0125, 0.006, 0.003)
MODELS = ("S", "L", "LE")
POOLS = ("v2", "v3a", "v3b", "v3c", "v3d", "v3e")


def lead_of(tr):
    poly = P.centerline(np.array(tr["gt"]))
    best = None
    for a in tr["agents"]:
        if not a["cat"].startswith(P.LEADCAT) or a["k"][0] != 0:
            continue
        p = np.array([a["x"][0], a["y"][0]])
        lat, s = P.project(poly, p)
        if lat <= 1.5 and 3.5 <= s <= 80 and (best is None or s < best["s"]):
            best = {
                "s": s,
                "D": max(0.5, float(np.hypot(p[0] - P.CAM_X, p[1])) - a["l"] / 2),
                "x": float(p[0]),
                "y": float(p[1]),
                "l": float(a["l"]),
            }
    return best


def render(job):
    sc, pool, si, D, box = job
    pd = ROOT / "data" / f"twin_pairs_{pool}"
    out = {"gain": {}, "a": {}, "aJ": None}
    crop = None
    front = f"{si:02d}13_0.jpg"
    if box is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        crop = (max(0, y1 - PAD), min(900, y2 + PAD), max(0, x1 - PAD), min(1600, x2 + PAD))
        if crop[1] - crop[0] <= 2 * PAD + 4 or crop[3] - crop[2] <= 2 * PAD + 4:
            crop = None
    for ci in range(3):
        for fi in range(4):
            n = f"{si:02d}{ci}{fi}_0.jpg"
            EJ, d = F.load(pd, n)
            for k, t in enumerate(LEVELS):
                V = 3.912 * D / -np.log(t)
                for m in MODELS:
                    E, g = F.fog(EJ, d, V, m)
                    f = pd / f"c1{m}_{k}" / n
                    Image.fromarray((E * 255).astype(np.uint8)).save(f)
                    if n == front:
                        out["gain"][f"{m}_{k}"] = g
                        if crop is not None:
                            X = (
                                np.asarray(Image.open(f).convert("RGB"), np.float64)[
                                    crop[0] : crop[1], crop[2] : crop[3]
                                ]
                                / 255
                            )
                            J = EJ[crop[0] : crop[1], crop[2] : crop[3]]
                            a, T, aJ = amp(X, J)
                            out["a"][f"{m}_{k}"] = a
                            out["aJ"] = aJ
    return (sc, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a_ = ap.parse_args()
    tracks = {t["scene"]: t for t in json.load(open(W / "por_tracks.json")) if t["pool"] != "val99"}
    clear = {r["key"]: r for r in json.load(open(W / "por_p1_rows.json")) if r["cond"] == "clear"}
    boxes = json.load(open(W / "nusc_car_boxes.json"))
    idx = {}
    for pool in POOLS:
        meta = json.load(open(ROOT / "data" / f"twin_pairs_{pool}" / "metadata.json"))
        n = 0
        while f"{n:02d}00_0.jpg" in meta:
            idx[meta[f"{n:02d}00_0.jpg"]["scene"]] = (pool, n)
            n += 1
    el = sorted((k for k, r in clear.items() if r["has_lead"] and r["m"] >= 0.5))
    jobs = []
    info = {}
    for sc in el:
        L = lead_of(tracks[sc])
        assert abs(L["D"] - clear[sc]["D"]) < 1e-06, sc
        pool, si = idx[sc]
        b = boxes.get(sc, {})
        cand = [
            c
            for c in b.get("boxes", [])
            if abs(c["z"] - (L["x"] - 1.5)) < 2.0
            and abs(c["x_lat"] + L["y"]) < 2.0
            and (abs(c["wlh"][1] - L["l"]) < 0.06)
        ]
        box = cand[0] if len(cand) == 1 and cand[0]["inside"] >= 0.5 else None
        if box is not None:
            assert b["img"] == f"{si:02d}13_0.jpg", (sc, b["img"])
        info[sc] = {
            "pool": pool,
            "si": si,
            "D": L["D"],
            "m0": clear[sc]["m"],
            "V": [3.912 * L["D"] / -np.log(t) for t in LEVELS],
            "box": box["bbox"] if box else None,
            "box_area": (box["bbox"][2] - box["bbox"][0]) * (box["bbox"][3] - box["bbox"][1])
            if box
            else None,
        }
        jobs.append((sc, pool, si, L["D"], box["bbox"] if box else None))
    print(
        "Eligible scenes",
        len(el),
        "| usable 2D boxes",
        sum((v["box"] is not None for v in info.values())),
        "| by pool",
        {p: sum((v["pool"] == p for v in info.values())) for p in POOLS},
    )
    plan = {p: {} for p in POOLS}
    conds = [f"c1{m}_{k}" for m in MODELS for k in range(len(LEVELS))]
    det = {}
    for sc, v in info.items():
        plan[v["pool"]][str(v["si"])] = list(conds)
    for p in POOLS:
        first = sorted(((v["si"], sc) for sc, v in info.items() if v["pool"] == p))[0]
        plan[p][str(first[0])] = ["clear"] + plan[p][str(first[0])]
        det[p] = first[1]
    if a_.dry:
        print(
            "Conditions per scene",
            len(conds),
            "| total",
            sum((len(c) for p in POOLS for c in plan[p].values())),
            "scene and condition pairs",
        )
        return
    for p in POOLS:
        for c in conds:
            (ROOT / "data" / f"twin_pairs_{p}" / c).mkdir(exist_ok=True)
    with ThreadPoolExecutor(12) as ex:
        for i, (sc, out) in enumerate(ex.map(render, jobs)):
            info[sc].update(out)
            if i % 10 == 0:
                print(f"[{i + 1}/{len(jobs)}] {sc}", flush=True)
    for p in POOLS:
        (W / f"c1_plan_{p}.json").write_text(
            json.dumps(
                {
                    "court": "c1",
                    "pairs_dir": f"data/twin_pairs_{p}",
                    "scenes": plan[p],
                    "n_scene_conds": sum((len(v) for v in plan[p].values())),
                },
                indent=1,
            )
        )
    (W / "c1_build.json").write_text(
        json.dumps(
            {
                "levels": list(LEVELS),
                "models": list(MODELS),
                "scenes": info,
                "determinism": det,
                "n_scene_conds": {p: sum((len(v) for v in plan[p].values())) for p in POOLS},
            },
            indent=1,
        )
    )
    print(
        "Scene and condition pairs",
        {p: sum((len(v) for v in plan[p].values())) for p in POOLS},
        "total",
        sum((len(c) for p in POOLS for c in plan[p].values())),
    )


if __name__ == "__main__":
    main()
