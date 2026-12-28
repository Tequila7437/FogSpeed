import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import wP_fx as F
import wP_nav as NV

W = ROOT / "outputs/w2"
H = W / "hugsim"
SC = "scene-0167"
FOGS = ("S80", "S40")
CHK = [("S40", 0), ("S80", 1)]
MODE = {"n": "route", "e": "ego", "b": "bars", "r": "route"}
LANE = "lane_path_scene-0167.json"
VLSP = "vls_path_scene-0167.json"
ARM = {"n": "lane", "e": "ego", "b": "bars"}


def cmd_items():
    nav = {(q["scene"], q["fog"], q["r"]): q["seeds"] for q in json.load(open(W / "nav_items.json"))}
    out = [
        {
            "name": f"{SC}_nl_{f}_vr{r:02d}",
            "scene": SC,
            "fog": f,
            "r": r,
            "mode": "route",
            "path": VLSP,
            "arm": "check",
            "seeds": nav[SC, f, r],
        }
        for f, r in CHK
    ]
    out += [
        {
            "name": f"{SC}_nl_{f}_v{m}{r:02d}",
            "scene": SC,
            "fog": f,
            "r": r,
            "mode": MODE[m],
            "path": LANE,
            "arm": ARM[m],
            "seeds": nav[SC, f, r],
        }
        for r in range(32)
        for f in FOGS
        for m in ("n", "e", "b")
    ]
    fp = W / "vlc2_items.json"
    assert not fp.exists()
    fp.write_text(json.dumps(out, indent=0))
    print(f"Saved {len(out)} runs to {fp}")
    sm = [q for q in out if q["fog"] == "S40" and q["r"] == 0 and (q["arm"] in ("lane", "bars"))]
    fs = W / "vlc2_smoke_items.json"
    assert not fs.exists()
    fs.write_text(json.dumps(sm))
    print([q["name"] for q in sm], "→", fs)


def plans(p):
    return [
        e
        for e in (json.loads(z) for z in open(p / "client_log.jsonl") if z.strip())
        if e.get("kind") == "plan"
    ]


def boot(d, seed):
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def cmd_verdict():
    d = H / "clvlc"
    items = json.load(open(W / "vlc2_items.json"))
    R = {}
    bad = []
    from scipy.spatial import cKDTree

    LP = np.asarray(json.load(open(W / LANE)), float)
    KL = cKDTree(LP)

    def lat(L):
        q = np.array([[e["x"], e["y"]] for e in L if 25.0 <= e["x"] <= 40.0])
        return float(np.mean(q[:, 1] - LP[KL.query(q)[1], 1])) if len(q) else np.nan

    for q in items:
        p = d / q["name"]
        p0 = H / "clnav" / f"{SC}_nl_{q['fog']}_nv{q['r']:02d}"
        pl = H / "clvls" / f"{SC}_nl_{q['fog']}_vl{q['r']:02d}"
        if not (p / "run.json").exists():
            bad.append(q["name"] + " missing")
            continue
        J = json.load(open(p / "run.json"))
        J0 = json.load(open(p0 / "run.json"))
        JL = json.load(open(pl / "run.json"))
        P = plans(p)
        ok = (
            [int(e["seed"]) for e in P] == q["seeds"][: len(P)]
            and J["scenario"] == J0["scenario"]
            and (J["fog_v"] == J0["fog_v"])
            and (J["outcome"] not in ("error", "client_none"))
        )
        ok &= (
            J.get("line_mode") == q["mode"]
            and J.get("line_path", "").endswith("outputs/w2/" + q["path"])
            and all(
                (
                    J.get(k) == JL.get(k)
                    for k in ("line_after_fog", "line_offsets", "line_color", "line_width", "line_arm")
                )
            )
        )
        if not ok:
            bad.append(q["name"] + " seed, scenario, fog, or line parameter mismatch")
        if q["arm"] == "check":
            strip = lambda R: [{k: v for k, v in e.items() if k != "infer_s"} for e in R]
            if not (J["log"] == JL["log"] and strip(P) == strip(plans(pl))):
                bad.append(q["name"] + " replay differs from the VLS reference")
            continue
        L = J["log"]
        la = [
            e["line"]["CAM_FRONT"]
            for e in L
            if isinstance(e.get("line"), dict) and "CAM_FRONT" in e["line"]
        ]
        R[q["fog"], q["r"], q["arm"]] = {
            "s48": F.s48(np.array([e["v"] for e in L])),
            "dep": NV.departed(SC, L),
            "line": float(np.mean(la)) if la else 0.0,
            "lat": lat(L),
        }
        for m, JJ in (("none", J0), ("vls", JL)):
            if (q["fog"], q["r"], m) not in R:
                R[q["fog"], q["r"], m] = {
                    "s48": F.s48(np.array([e["v"] for e in JJ["log"]])),
                    "dep": NV.departed(SC, JJ["log"]),
                    "line": 0.0,
                    "lat": lat(JJ["log"]),
                }
    rep = {"n": len(R), "bad": bad}
    rep["VLC-0"] = bool(len(R) == 320 and (not bad))
    print(
        f"{len(R)} paired runs (expected 320 with 64 no-line and 64 VLS controls) | {len(bad)} discrepancies {bad[:4]} | {('pass' if rep['VLC-0'] else 'fail')}"
    )
    if len(R) < 320:
        print("The paired comparison requires all runs")
        (W / "vlc_verdict.json").write_text(json.dumps(rep, indent=1))
        return
    K = [(f, r) for f in FOGS for r in range(32)]
    S = {m: np.array([R[k + (m,)]["s48"] for k in K]) for m in ("none", "vls", "lane", "ego", "bars")}
    d1 = S["ego"] - S["none"]
    c1 = boot(d1, 20261351)
    d2 = S["lane"] - S["ego"]
    c2 = boot(d2, 20261352)
    d3 = S["bars"] - S["none"]
    c3 = boot(d3, 20261353)
    d4 = S["lane"] - S["none"]
    c4 = boot(d4, 20261354)
    d5 = S["vls"] - S["none"]
    c5 = boot(d5, 20261355)
    rep["ego_vs_none"] = [float(d1.mean()), c1]
    rep["lane_vs_ego"] = [float(d2.mean()), c2]
    rep["bars_vs_none"] = [float(d3.mean()), c3]
    rep["lane_vs_none"] = [float(d4.mean()), c4]
    rep["vls_vs_none"] = [float(d5.mean()), c5]
    rep["VLC-1"] = bool(d1.mean() >= 0.5 and c1[0] > 0)
    rep["VLC-2"] = bool(d2.mean() >= 0.5 and c2[0] > 0)
    for m in ("none", "vls", "lane", "ego", "bars"):
        rep[m] = {
            f: {
                "s48": float(np.mean([R[f, r, m]["s48"] for r in range(32)])),
                "dep": float(np.mean([R[f, r, m]["dep"] for r in range(32)])),
                "line": float(np.mean([R[f, r, m]["line"] for r in range(32)])),
                "lat": float(np.nanmedian([R[f, r, m]["lat"] for r in range(32)])),
            }
            for f in FOGS
        }
        print(
            f"   {m}:"
            + ";".join(
                (
                    f"{f} s48 {rep[m][f]['s48']:.2f} departures {rep[m][f]['dep']:.2f} lane center offset {rep[m][f]['lat']:+.2f} m, front view covered by lines {rep[m][f]['line']:.4f}"
                    for f in FOGS
                )
            )
        )
    print(
        f"Vehicle-relative edges minus no lines {d1.mean():+.2f} [{c1[0]:+.2f}, {c1[1]:+.2f}] | {('pass' if rep['VLC-1'] else 'fail')}"
    )
    print(
        f"Lane-aligned edges minus vehicle-relative edges {d2.mean():+.2f} [{c2[0]:+.2f}, {c2[1]:+.2f}] | {('pass' if rep['VLC-2'] else 'fail')}"
    )
    print(
        f"   Transverse lines minus no lines {d3.mean():+.2f} [{c3[0]:+.2f}, {c3[1]:+.2f}] | lane-aligned minus no lines {d4.mean():+.2f} [{c4[0]:+.2f}, {c4[1]:+.2f}] | VLS minus no lines {d5.mean():+.2f} [{c5[0]:+.2f}, {c5[1]:+.2f}]"
    )
    (W / "vlc_verdict.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    {"items": cmd_items, "verdict": cmd_verdict}[sys.argv[1]]()
