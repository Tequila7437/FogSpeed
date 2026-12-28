import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wS4_common import GRU_DCAR, GRU_LEVELS
from wS12_render_arms import OUT as RENDER, prereg_gate, DAY_ARMS, NIGHT_ARMS

ROOT = Path(__file__).resolve().parent.parent
PL = ROOT / "outputs/p12_prep/plans"
Q = {"Q1": "Can you see a vehicle ahead in our lane? Answer yes or no."}


def rel(p):
    return os.path.relpath(p, ROOT)


def items(levels, ks, scenes=(2, 3, 4)):
    out = []
    for dn, arms in (("day", DAY_ARMS), ("night", NIGHT_ARMS)):
        for sc in scenes:
            for arm in arms:
                for V in levels:
                    for k in ks:
                        out.append(
                            {
                                "img": rel(RENDER / arm / f"scene{sc}_{dn}_fog{V}_{k}.png"),
                                "cond": arm,
                                "tag": f"{arm}|{sc}|{dn}|{V}|{k}",
                                "chamber": "GRU",
                                "scene": sc,
                                "dn": dn,
                                "level": V,
                                "k": k,
                                "t3": math.exp(-3.0 * GRU_DCAR[sc] / V),
                                "qs": ["Q1"],
                            }
                        )
    return out


def write_plan(name, its):
    miss = [it["img"] for it in its if not (ROOT / it["img"]).exists()]
    p = PL / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"questions": Q, "items": its, "greedy_tokens": 48}, ensure_ascii=False))
    cnt = {}
    for it in its:
        cnt[f"{it['dn']}|{it['cond']}"] = cnt.get(f"{it['dn']}|{it['cond']}", 0) + 1
    return {
        "file": rel(p),
        "n": len(its),
        "by_cond": cnt,
        "missing": len(miss),
        "missing_examples": miss[:3],
        "md5": hashlib.md5(p.read_bytes()).hexdigest(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--prereg", default="")
    a = ap.parse_args()
    if a.smoke:
        rep = {
            "mode": "smoke",
            "plan": write_plan(
                "smoke_vqa_p12.json", [it for it in items([30, 50, 100], [0], scenes=(4,))]
            ),
        }
    else:
        prereg_gate(a.prereg)
        rep = {
            "mode": "full",
            "prereg": a.prereg,
            "plan": write_plan("vqa_p12.json", items(GRU_LEVELS, range(10))),
        }
    (PL / ("manifest_smoke.json" if a.smoke else "manifest.json")).write_text(
        json.dumps(rep, ensure_ascii=False, indent=1)
    )
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
