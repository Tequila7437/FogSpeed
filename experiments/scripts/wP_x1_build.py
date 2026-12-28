import json
import sys
from pathlib import Path
import numpy as np
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "outputs/w2"
sys.path.insert(0, str(ROOT / "scripts"))
from wP_safe_pickle import safe_load

COURT = ROOT / "data/nusc6_val30"
REMOTE = str(_ROOT / "data/nusc6_val30")
CONDS = ["clear"] + [f"fog{f}_v{V}" for f in ("S", "L", "LE") for V in (20, 40, 80)]


def quat(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def path_lidar(infos, f):
    a = infos[f]
    Rg = quat(a["ego2global_rotation"])
    tg = np.asarray(a["ego2global_translation"], float)
    Rl = quat(a["lidar2ego_rotation"])
    tl = np.asarray(a["lidar2ego_translation"], float)
    to_l = lambda pe: (pe - tl) @ Rl
    P = [to_l(np.zeros(3))[:2]]
    j = f + 1
    while j < len(infos) and infos[j]["scene_token"] == a["scene_token"]:
        pe = (np.asarray(infos[j]["ego2global_translation"], float) - tg) @ Rg
        p = to_l(pe)[:2]
        if np.linalg.norm(p - P[-1]) > 0.5:
            P.append(p)
        j += 1
    P = np.array(P)
    L = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0
    d = P[-1] - P[-2] if len(P) > 1 else to_l(np.array([1.0, 0, 0]))[:2] - P[0]
    d = d / np.linalg.norm(d)
    if L < 60.0:
        P = np.vstack([P, P[-1] + d * (60.0 - L + 5.0)])
    return P


def project(P, q):
    seg = np.diff(P, axis=0)
    sl = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0], np.cumsum(sl)])
    best = (1000000000.0, 0.0)
    for i in range(len(seg)):
        u = float(np.clip(np.dot(q - P[i], seg[i]) / sl[i] ** 2, 0, 1))
        c = P[i] + u * seg[i]
        dist = float(np.linalg.norm(q - c))
        if dist < best[0]:
            best = (dist, float(cum[i] + u * sl[i]))
    return best


def main():
    infos = safe_load(COURT / "nuscenes_infos_temporal_val_court.pkl")["infos"]
    O = json.load(open(W / "u1/objects.json"))
    rows, frames = (O["rows"], O["frames"])
    byf = {}
    for r in rows:
        byf.setdefault(r["f"], []).append(r)
    out = []
    for f, inf in enumerate(infos):
        P = path_lidar(infos, f)
        name = Path(inf["cams"]["CAM_FRONT"]["data_path"]).name
        cand = []
        for r in byf.get(f, []):
            if r["cam"] != "CAM_FRONT":
                continue
            lat, s = project(P, np.array([r["x"], r["y"]]))
            if lat <= 2.0 and 2.0 < s <= 50.0:
                cand.append((s, lat, r))
        G = np.asarray(frames[f]["veh_xy"], float).reshape(-1, 2)
        near = [project(P, g) for g in G]
        any_veh = any((lat <= 4.0 and 0.0 < s <= 60.0 for lat, s in near))
        if cand:
            s, lat, r = min(cand, key=lambda x: x[0])
            out.append(
                {
                    "f": f,
                    "token": inf["token"],
                    "scene": inf["scene_token"],
                    "kind": "lead",
                    "o": r["o"],
                    "s": s,
                    "lat": lat,
                    "d_obj": r["d_obj"],
                    "d_cam": r["d_cam"],
                    "vis": r["vis"],
                    "name": r["name"],
                    "box": r["box"],
                    "img": name,
                }
            )
        elif not any_veh:
            out.append(
                {"f": f, "token": inf["token"], "scene": inf["scene_token"], "kind": "neg", "img": name}
            )
    lead = [x for x in out if x["kind"] == "lead"]
    neg = [x for x in out if x["kind"] == "neg"]
    print(
        f"{len(lead)} lead vehicle frames ({len({x['scene'] for x in lead})} scenes), {len(neg)} empty frames ({len({x['scene'] for x in neg})} scenes), {len(infos) - len(out)} other frames"
    )
    d = np.array([x["d_obj"] for x in lead])
    print(
        "Lead vehicle distance at the 10th, 50th, and 90th percentiles",
        np.round(np.percentile(d, [10, 50, 90]), 1),
        "Visibility category",
        {v: sum((x["vis"] == v for x in lead)) for v in (1, 2, 3, 4)},
        "Category",
        {n: sum((x["name"] == n for x in lead)) for n in sorted({x["name"] for x in lead})},
    )
    for V in (20, 40, 80):
        t = np.exp(-3.912 * d / V)
        print(
            f"  V {V} | frame counts by t (>0.3, 0.3–0.1, 0.1–0.03, 0.03–0.01, <0.01)",
            [
                int(((t > a) & (t <= b)).sum())
                for a, b in ((0.3, 1), (0.1, 0.3), (0.03, 0.1), (0.01, 0.03), (0, 0.01))
            ],
        )
    (W / "x1_build.json").write_text(json.dumps({"frames": out, "conds": CONDS}))
    items = [
        {
            "img": f"{REMOTE}/{c}/samples/CAM_FRONT/{x['img']}",
            "cond": c,
            "tag": f"{x['f']}",
            "kind": x["kind"],
            "qs": ["Q1"],
        }
        for c in CONDS
        for x in out
    ]
    plan = {
        "questions": {"Q1": "Can you see a vehicle ahead in our lane? Answer yes or no."},
        "items": items,
        "greedy_tokens": 48,
    }
    (ROOT / "cluster_hugsim/plans/vqa_x1.json").write_text(json.dumps(plan))
    print("Planned queries", len(items), "→ cluster_hugsim/plans/vqa_x1.json")


if __name__ == "__main__":
    main()
