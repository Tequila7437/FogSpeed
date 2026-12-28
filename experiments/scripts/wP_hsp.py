import json
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import wP_fx as F
import wP_nav as NV

W = ROOT / "outputs/w2"
H = W / "hugsim"
SC = "scene-0138"
FOGS = ("S80", "S40")
CHK = [("S40", 0), ("S80", 1)]


def cmd_items():
    nav = {(q["scene"], q["fog"], q["r"]): q["seeds"] for q in json.load(open(W / "nav_items.json"))}
    out = [
        {
            "name": f"{SC}_nl_{f}_h0{r:02d}",
            "scene": SC,
            "fog": f,
            "r": r,
            "hc": 0,
            "seeds": nav[SC, f, r],
        }
        for f, r in CHK
    ]
    out += [
        {
            "name": f"{SC}_nl_{f}_h{hc}{r:02d}",
            "scene": SC,
            "fog": f,
            "r": r,
            "hc": hc,
            "seeds": nav[SC, f, r],
        }
        for r in range(32)
        for f in FOGS
        for hc in (1, 2, 3)
    ]
    fp = W / "hsp_items.json"
    assert not fp.exists()
    fp.write_text(json.dumps(out, indent=0))
    print(f"Saved {len(out)} runs to {fp}")


def plans(p):
    return [
        e
        for e in (json.loads(z) for z in open(p / "client_log.jsonl") if z.strip())
        if e.get("kind") == "plan"
    ]


def summ(L):
    x = np.array([e["x"] for e in L])
    v = np.array([e["v"] for e in L])
    i = int(np.searchsorted(x, 38.0)) if x.max() >= 38.0 else None
    return {
        "dep": NV.departed(SC, L),
        "s48": F.s48(v),
        "v38": float(v[min(i, len(v) - 1)]) if i is not None else None,
        "yawmin": float(np.degrees(min((e["yaw"] for e in L)))),
    }


def cmd_verdict():
    d = H / "clhsp"
    items = json.load(open(W / "hsp_items.json"))
    SL = {}
    R = {}
    bad = []
    for f in sorted(d.glob("srv_*.log*")):
        for l in open(f, errors="ignore"):
            m = re.match("== run \\d+: (\\S+) seed .* clamp (\\d+)", l)
            if m:
                SL[Path(m.group(1)).name] = int(m.group(2))
    for q in items:
        p = d / q["name"]
        p0 = H / "clnav" / f"{SC}_nl_{q['fog']}_nv{q['r']:02d}"
        if not (p / "run.json").exists():
            bad.append(q["name"] + " missing")
            continue
        J = json.load(open(p / "run.json"))
        J0 = json.load(open(p0 / "run.json"))
        P = plans(p)
        ok = (
            [int(e["seed"]) for e in P] == q["seeds"][: len(P)]
            and J["scenario"] == J0["scenario"]
            and (J["fog_v"] == J0["fog_v"])
            and (SL.get(q["name"]) == q["hc"])
            and (J["outcome"] not in ("error", "client_none"))
        )
        ok &= (
            all((e.get("hist_mode") == q["hc"] for e in P))
            if q["hc"] >= 2
            else all(("hist_mode" not in e for e in P))
        )
        if not ok:
            bad.append(q["name"] + " seed, scenario, fog, or history mismatch")
        if q["hc"] == 0:
            P0 = plans(p0)
            strip = lambda R: [{k: v for k, v in e.items() if k != "infer_s"} for e in R]
            if not (J["log"] == J0["log"] and strip(P) == strip(P0)):
                bad.append(q["name"] + " replay differs from the navigation baseline")
            continue
        R[q["fog"], q["r"], q["hc"]] = summ(J["log"])
        if (q["fog"], q["r"], 0) not in R:
            R[q["fog"], q["r"], 0] = summ(J0["log"])
    rep = {"n": len(R), "bad": bad}
    rep["HSP-0"] = bool(len(R) == 256 and (not bad))
    print(
        f"{len(R)} paired runs (expected 256 including 64 navigation controls) | {len(bad)} discrepancies {bad[:4]} | {('pass' if rep['HSP-0'] else 'fail')}"
    )
    if len(R) < 256:
        print("The paired comparison requires all runs")
        (W / "hsp_verdict.json").write_text(json.dumps(rep, indent=1))
        return
    K = [(f, r) for f in FOGS for r in range(32)]
    D = {hc: np.array([R[k + (hc,)]["dep"] for k in K]) for hc in (0, 1, 2, 3)}

    def cmp(x, y):
        n10, n01, p = NV.mcnemar(D[x], D[y])
        return [float(D[y].mean() - D[x].mean()), n10, n01, p]

    rep["h1_vs_0"] = cmp(0, 1)
    rep["h2_vs_3"] = cmp(3, 2)
    rep["h2_vs_0"] = cmp(0, 2)
    rep["h3_vs_0"] = cmp(0, 3)
    rep["HSP-1"] = bool(rep["h1_vs_0"][0] <= -0.3 and rep["h1_vs_0"][3] < 0.05)
    rep["HSP-2"] = bool(rep["h2_vs_3"][0] <= -0.15 and rep["h2_vs_3"][3] < 0.05)
    NM = {0: "recorded", 1: "straight constant speed", 2: "no deceleration", 3: "no steering"}
    for hc in (0, 1, 2, 3):
        rep[f"h{hc}"] = {
            f: {
                "dep": float(np.mean([R[f, r, hc]["dep"] for r in range(32)])),
                "s48": float(np.mean([R[f, r, hc]["s48"] for r in range(32)])),
                "v38": float(
                    np.nanmedian(
                        [
                            R[f, r, hc]["v38"] if R[f, r, hc]["v38"] is not None else np.nan
                            for r in range(32)
                        ]
                    )
                ),
                "yawmin_med": float(np.median([R[f, r, hc]["yawmin"] for r in range(32)])),
            }
            for f in FOGS
        }
        print(
            f"   {NM[hc]}(hc {hc}):"
            + ";".join(
                (
                    f"{f} departures {rep[f'h{hc}'][f]['dep']:.2f} s48 {rep[f'h{hc}'][f]['s48']:.2f} speed at x=38 m {rep[f'h{hc}'][f]['v38']:.2f} median peak heading {rep[f'h{hc}'][f]['yawmin_med']:+.1f}°"
                    for f in FOGS
                )
            )
        )
    a = rep["h1_vs_0"]
    b = rep["h2_vs_3"]
    print(
        f"Straight constant speed minus recorded {a[0]:+.2f} | departures only with constant speed {a[1]}, only with recorded history {a[2]} | p {a[3]:.3g} | {('pass' if rep['HSP-1'] else 'fail')}"
    )
    print(
        f"No deceleration minus no steering {b[0]:+.2f} | departures only without deceleration {b[1]}, only without steering {b[2]} | p {b[3]:.3g} | {('pass' if rep['HSP-2'] else 'fail')}"
    )
    for k, nm in (("h2_vs_0", "no deceleration minus recorded"), ("h3_vs_0", "no steering minus recorded")):
        c = rep[k]
        print(f"   {nm} {c[0]:+.2f} ({c[1]} vs. {c[2]}), p {c[3]:.3g}")
    (W / "hsp_verdict.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    {"items": cmd_items, "verdict": cmd_verdict}[sys.argv[1]]()
