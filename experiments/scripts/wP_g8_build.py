import argparse
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "outputs/w2"
R = Path(str(_ROOT / "data/PixelAccurateBenchmark/data"))
RGB = R / "rgb_left_8bit/rgb_left_8bit"
DEP = R / "intermetric_rgb_left/intermetric_rgb_left"
OUT = Path(str(_ROOT / "data/chamber_g8"))
LEVELS = list(range(20, 101, 5))
GAMMA = 2.2
SCENES = (1, 2, 3, 4)
DN = ("day", "night")
FAMS = ("S", "L", "Lg")


def rd(name):
    return np.asarray(Image.open(RGB / name).convert("RGB"), np.float64) / 255


def cell(args):
    sc, dn = args
    d = np.load(DEP / f"scene{sc}.npz")["arr_0"].astype(np.float64)
    far = d >= 20.0
    A = np.median(np.concatenate([rd(f"scene{sc}_{dn}_fog20_{k}.png")[far] for k in range(10)]), 0)
    gains = {}
    for V in LEVELS:
        t = np.exp(-2.996 * d / V)[:, :, None]
        for k in range(10):
            J = rd(f"scene{sc}_{dn}_clear_{k}.png")
            F = rd(f"scene{sc}_{dn}_fog{V}_{k}.png")
            S = np.clip(J * t + A * (1 - t), 0, 1)
            L = J**GAMMA * t + A**GAMMA * (1 - t)
            g = float((F**GAMMA).mean() / L.mean())
            gains[f"{V}_{k}"] = g
            for fam, I in (
                ("S", S),
                ("L", np.clip(L, 0, 1) ** (1 / GAMMA)),
                ("Lg", np.clip(g * L, 0, 1) ** (1 / GAMMA)),
            ):
                Image.fromarray((I * 255 + 0.5).astype(np.uint8)).save(
                    OUT / fam / f"scene{sc}_{dn}_fog{V}_{k}.png"
                )
    return (
        sc,
        dn,
        A.round(4).tolist(),
        {str(V): float(np.median([gains[f"{V}_{k}"] for k in range(10)])) for V in LEVELS},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    for f in FAMS:
        (OUT / f).mkdir(parents=True, exist_ok=True)
    rep = {"A": {}, "gain_median": {}}
    with Pool(a.workers) as pool:
        for sc, dn, A, g in pool.imap_unordered(cell, [(sc, dn) for sc in SCENES for dn in DN]):
            rep["A"][f"{sc}|{dn}"] = A
            rep["gain_median"][f"{sc}|{dn}"] = g
            print(
                f"Scene {sc} {dn} | A {A} | median gains at 20, 40, and 100 m: {g['20']:.2f} {g['40']:.2f} {g['100']:.2f}",
                flush=True,
            )
    items = []
    for sc in SCENES:
        for dn in DN:
            for k in range(10):
                items.append(
                    {
                        "img": str(RGB / f"scene{sc}_{dn}_clear_{k}.png"),
                        "cond": "real",
                        "scene": sc,
                        "dn": dn,
                        "level": 0,
                        "k": k,
                        "tag": f"real|{sc}|{dn}|0|{k}",
                        "qs": ["Q1"],
                    }
                )
            for V in LEVELS:
                for k in range(10):
                    items.append(
                        {
                            "img": str(RGB / f"scene{sc}_{dn}_fog{V}_{k}.png"),
                            "cond": "real",
                            "scene": sc,
                            "dn": dn,
                            "level": V,
                            "k": k,
                            "tag": f"real|{sc}|{dn}|{V}|{k}",
                            "qs": ["Q1"],
                        }
                    )
                    for fam in FAMS:
                        items.append(
                            {
                                "img": str(OUT / fam / f"scene{sc}_{dn}_fog{V}_{k}.png"),
                                "cond": fam,
                                "scene": sc,
                                "dn": dn,
                                "level": V,
                                "k": k,
                                "tag": f"{fam}|{sc}|{dn}|{V}|{k}",
                                "qs": ["Q1"],
                            }
                        )
    for sc in SCENES:
        for dn in DN:
            for lv in (0, 20, 40, 80):
                for k in range(10):
                    items.append(
                        {
                            "img": str(
                                RGB
                                / (
                                    f"scene{sc}_{dn}_clear_{k}.png"
                                    if lv == 0
                                    else f"scene{sc}_{dn}_fog{lv}_{k}.png"
                                )
                            ),
                            "cond": "real_q2",
                            "scene": sc,
                            "dn": dn,
                            "level": lv,
                            "k": k,
                            "tag": f"q2|{sc}|{dn}|{lv}|{k}",
                            "qs": ["Q2"],
                            "text": True,
                        }
                    )
    plan = {
        "questions": {
            "Q1": "Can you see a vehicle ahead in our lane? Answer yes or no.",
            "Q2": "Is it foggy? Answer yes or no.",
        },
        "items": items,
        "greedy_tokens": 48,
    }
    (W / "g8_plan.json").write_text(json.dumps(plan))
    rep["n_items"] = len(items)
    (W / "g8_build.json").write_text(json.dumps(rep, indent=1))
    print("Planned queries", len(items), "→", W / "g8_plan.json")


if __name__ == "__main__":
    main()
