import argparse
import json
from pathlib import Path
import numpy as np

EGO_FRONT = 1.5
HEIGHT = -0.3


def path_of(v):
    a, b = (np.array(v["a"]), np.array(v["b"]))
    keep = np.concatenate([[True], np.hypot(np.diff(a), np.diff(b)) > 0.05])
    a, b = (a[keep], b[keep])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(a), np.diff(b)))])
    return (a, b, s)


def at(a, b, s, sq, win=2.0):
    p = np.array([np.interp(sq, s, a), np.interp(sq, s, b)])
    lo, hi = (max(sq - win, 0.0), min(sq + win, s[-1]))
    d = np.array([np.interp(hi, s, a) - np.interp(lo, s, a), np.interp(hi, s, b) - np.interp(lo, s, b)])
    return (p, float(np.arctan2(d[0], d[1])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", required=True)
    ap.add_argument("--wlh", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--gaps", default="60")
    ap.add_argument("--v0", default="5,10")
    ap.add_argument("--models", required=True)
    ap.add_argument("--no-lead", action="store_true", help="No lead")
    ap.add_argument("--lead-v", type=float, default=0.0, help="Lead v")
    a_ = ap.parse_args()
    paths = json.load(open(a_.paths))
    wlh = json.load(open(a_.wlh))["wlh"]
    out = Path(a_.out)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for sc in a_.scenes.split(","):
        a, b, s = path_of(paths[sc])
        n90 = 0.9 * s[-1]
        for v0 in [float(x) for x in a_.v0.split(",")]:
            base = {
                "load_HD_map": False,
                "start_euler": [0.0, 0.0, 0.0],
                "start_ab": [0.0, 0.0],
                "start_velo": v0,
                "start_steer": 0,
                "scene_name": sc,
                "iteration": 30000,
            }
            if a_.no_lead:
                mode = f"nolead_v{v0:g}"
                (out / f"{sc}-{mode}.yaml").write_text(
                    json.dumps({"mode": mode, "plan_list": [], **base}, indent=1)
                )
                index.append(
                    {
                        "scene": sc,
                        "mode": mode,
                        "v0": v0,
                        "gap0": None,
                        "model": None,
                        "file": f"{sc}-{mode}.yaml",
                        "path_len": float(s[-1]),
                    }
                )
            for gap in [float(x) for x in a_.gaps.split(",")]:
                for mi, m in enumerate(a_.models.split(",")):
                    w, l, h = wlh[m]
                    sL = gap + EGO_FRONT + l / 2
                    if sL + l / 2 + 5.0 > n90:
                        print(f"Skipping {sc} with gap {gap:g} because the path is only {s[-1]:.0f} m long")
                        continue
                    p, th = at(a, b, s, sL)
                    mode = f"lead_g{gap:g}_v{v0:g}_m{mi}" + (
                        f"_lv{a_.lead_v:g}" if a_.lead_v > 0 else ""
                    )
                    y = {
                        "mode": mode,
                        "plan_list": [
                            [
                                round(float(p[0]), 3),
                                round(float(p[1]), 3),
                                HEIGHT,
                                round(-th, 4),
                                float(a_.lead_v),
                                m,
                                "ConstantPlanner",
                                {},
                            ]
                        ],
                        **base,
                    }
                    (out / f"{sc}-{mode}.yaml").write_text(json.dumps(y, indent=1))
                    index.append(
                        {
                            "scene": sc,
                            "mode": mode,
                            "v0": v0,
                            "gap0": gap,
                            "model": m,
                            "wlh": [w, l, h],
                            "lead_ab": [float(p[0]), float(p[1])],
                            "lead_theta": th,
                            "sL": sL,
                            "lead_v": float(a_.lead_v),
                            "file": f"{sc}-{mode}.yaml",
                            "path_len": float(s[-1]),
                        }
                    )
    (out / "index.json").write_text(json.dumps(index, indent=1))
    print("Scenarios", len(index), "saved to", out)


if __name__ == "__main__":
    main()
