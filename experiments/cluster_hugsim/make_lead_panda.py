import json
import math
import os
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_scenarios as MS

STREETS = ("021", "028", "033", "034", "038", "044", "053", "090", "095", "113", "124")
MODEL = "2024_07_05_16_13_43"
HEIGHT = 0.12


def gap_fit(L, l, want):
    lim = 0.9 * L - 5.0 - l - MS.EGO_FRONT
    return float(want) if want <= lim else float(math.floor(lim))


def lead(v, gap, wlh):
    a, b, s = MS.path_of(v)
    w, l, h = wlh
    sL = gap + MS.EGO_FRONT + l / 2
    p, th = MS.at(a, b, s, sL)
    return (p, th, sL, float(s[-1]))


def selftest():
    n = 201
    z = np.linspace(0, 100, n)
    v = {"a": [0.0] * n, "b": z.tolist()}
    p, th, sL, L = lead(v, 60.0, (1.8, 4.0, 1.5))
    assert (
        abs(p[0]) < 1e-09 and abs(p[1] - 63.5) < 1e-06 and (abs(th) < 1e-09) and (abs(L - 100) < 1e-06)
    )
    v = {"a": z.tolist(), "b": z.tolist()}
    p, th, sL, L = lead(v, 60.0, (1.8, 4.0, 1.5))
    assert abs(th - math.pi / 4) < 1e-06 and abs(math.hypot(*p) - 63.5) < 1e-06
    assert (
        gap_fit(100, 4.0, 60) == 60.0
        and gap_fit(77.1, 3.9276, 60) == 58.0
        and (gap_fit(77.1, 3.9276, 45) == 45.0)
    )
    print("PandaSet lead vehicle placement check passed")


def main():
    if sys.argv[1] == "selftest":
        return selftest()
    P = json.load(open(sys.argv[1]))
    wlh = json.load(open(sys.argv[2]))["wlh"][MODEL]
    out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for sc in STREETS:
        v = P[f"pandaset/{sc}"]
        L = MS.path_of(v)[2][-1]
        for want in (60.0, 45.0):
            g = gap_fit(L, wlh[1], want)
            p, th, sL, L = lead(v, g, wlh)
            mode = f"lead_g{g:g}_v10_m0"
            y = {
                "mode": mode,
                "plan_list": [
                    [
                        round(float(p[0]), 3),
                        round(float(p[1]), 3),
                        HEIGHT,
                        round(-th, 4),
                        0.0,
                        MODEL,
                        "ConstantPlanner",
                        {},
                    ]
                ],
                "load_HD_map": False,
                "start_euler": [0.0, 0.0, 0.0],
                "start_ab": [0.0, 0.0],
                "start_velo": 10.0,
                "start_steer": 0,
                "scene_name": sc,
                "iteration": 30000,
            }
            (out / f"{sc}-{mode}.yaml").write_text(json.dumps(y, indent=1))
            index.append(
                {
                    "scene": sc,
                    "mode": mode,
                    "gap0": g,
                    "want": want,
                    "lead_ab": [float(p[0]), float(p[1])],
                    "lead_theta": th,
                    "sL": sL,
                    "path_len": L,
                    "file": f"{sc}-{mode}.yaml",
                }
            )
    (out / "index.json").write_text(json.dumps(index, indent=1))
    print("Scenarios", len(index), "saved to", out)
    for q in index:
        print(
            q["scene"],
            q["mode"],
            "lead vehicle",
            [round(x, 2) for x in q["lead_ab"]],
            "heading %.1f°" % math.degrees(q["lead_theta"]),
            "path length %.1f m" % q["path_len"],
        )


if __name__ == "__main__":
    main()
