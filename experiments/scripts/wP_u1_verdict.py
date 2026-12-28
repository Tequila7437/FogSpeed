import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "outputs/w2"
U = W / "u1"
sys.path.insert(0, str(ROOT / "scripts"))
from wP_safe_pickle import safe_load
from wP_c1_verdict import logistic

COURT = ROOT / "data/nusc6_val30"
VEH = ("car", "truck", "bus", "trailer", "construction_vehicle")
VEH_ID = {0, 1, 2, 3, 4}
NB = 2000
IMW, IMH = (1600, 900)
CAMS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]


def corners(b):
    x, y, z, w, l, h, yaw = b[:7]
    hd = -yaw - np.pi / 2
    c, s = (np.cos(hd), np.sin(hd))
    P = np.array(
        [[sx * l / 2, sy * w / 2, sz * h / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    )
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return P @ R.T + np.array([x, y, z])


def cmd_objects(a):
    from PIL import Image

    infos = safe_load(COURT / "nuscenes_infos_temporal_val_court.pkl")["infos"]
    rows = []
    frames = []
    n_fallback = 0
    for fi, inf in enumerate(infos):
        names = np.asarray(inf["gt_names"])
        gb = np.asarray(inf["gt_boxes"], float).reshape(-1, 7)
        isveh = np.isin(names, VEH)
        frames.append(
            {
                "token": inf["token"],
                "scene": inf["scene_token"],
                "veh_xy": gb[isveh][:, :2].round(3).tolist(),
                "veh_idx": np.where(isveh)[0].tolist(),
            }
        )
        cams = {}
        for cam in CAMS:
            c = inf["cams"][cam]
            cams[cam] = (
                np.asarray(c["sensor2lidar_rotation"], float),
                np.asarray(c["sensor2lidar_translation"], float),
                np.asarray(c["cam_intrinsic"], float),
                Path(c["data_path"]).name,
            )
        depth = {}
        for oi in np.where(isveh)[0]:
            b = gb[oi]
            r = float(np.hypot(b[0], b[1]))
            if not 5.0 <= r <= 50.0 or int(inf["num_lidar_pts"][oi]) < 1:
                continue
            best = None
            for cam, (R, t, K, base) in cams.items():
                pc = (b[:3] - t) @ R
                if pc[2] <= 1.0:
                    continue
                u, v = (K @ pc)[:2] / pc[2]
                if not (0 <= u < IMW and 0 <= v < IMH):
                    continue
                margin = min(u, IMW - u) / IMW
                if best is None or margin > best[0]:
                    best = (margin, cam, float(np.linalg.norm(pc)), u, v)
            if best is None:
                continue
            _, cam, dcam, u, v = best
            R, t, K, base = cams[cam]
            C = (corners(b) - t) @ R
            C = C[C[:, 2] > 0.5]
            d_obj = None
            if len(C) >= 4:
                uv = C @ K.T
                uv = uv[:, :2] / uv[:, 2:3]
                x0, y0 = np.clip(uv.min(0), [0, 0], [IMW - 1, IMH - 1])
                x1, y1 = np.clip(uv.max(0), [0, 0], [IMW - 1, IMH - 1])
                cx, cy, hw, hh = ((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 4, (y1 - y0) / 4)
                xa, xb, ya, yb = (
                    int(round(cx - hw)),
                    int(round(cx + hw)) + 1,
                    int(round(cy - hh)),
                    int(round(cy + hh)) + 1,
                )
                if cam not in depth:
                    depth[cam] = (
                        np.asarray(
                            Image.open(COURT / "depth_m" / cam / base.replace(".jpg", ".png")),
                            dtype=np.float64,
                        )
                        / 100.0
                    )
                patch = depth[cam][max(ya, 0) : yb, max(xa, 0) : xb]
                if patch.size >= 20:
                    d_obj = float(np.median(patch))
                box = [float(x0), float(y0), float(x1), float(y1)]
            else:
                box = None
            if d_obj is None:
                d_obj = dcam
                n_fallback += 1
            rows.append(
                {
                    "f": fi,
                    "o": int(oi),
                    "scene": inf["scene_token"],
                    "token": inf["token"],
                    "ins": str(inf["gt_ins_tokens"][oi]),
                    "name": str(names[oi]),
                    "x": float(b[0]),
                    "y": float(b[1]),
                    "r": r,
                    "cam": cam,
                    "d_cam": dcam,
                    "d_obj": d_obj,
                    "vis": int(inf["visibility_tokens"][oi]),
                    "npts": int(inf["num_lidar_pts"][oi]),
                    "box": box,
                }
            )
        if (fi + 1) % 200 == 0:
            print(f"  {fi + 1}/{len(infos)} frames, {len(rows)} objects", flush=True)
    U.mkdir(parents=True, exist_ok=True)
    (U / "objects.json").write_text(json.dumps({"rows": rows, "frames": frames}))
    d = np.array([r["d_obj"] for r in rows])
    dc = np.array([r["d_cam"] for r in rows])
    print(
        f"{len(rows)} object-frame pairs across {len({r['scene'] for r in rows})} scenes | {n_fallback} annotated distance fallbacks | median d_obj/d_cam {np.median(d / dc):.3f}, 10th and 90th percentiles {np.percentile(d / dc, 10):.3f} and {np.percentile(d / dc, 90):.3f}"
    )
    print("Objects per camera", {c: int(sum((r["cam"] == c for r in rows))) for c in CAMS})
    print("→", U / "objects.json")


def match(frames, det, key="trk", thr=None, rad=2.0):
    by = {d["token"]: d for d in det}
    hit = set()
    for fi, fr in enumerate(frames):
        d = by.get(fr["token"])
        if d is None or not fr["veh_xy"]:
            continue
        G = np.asarray(fr["veh_xy"], float)
        used = np.zeros(len(G), bool)
        if key == "trk":
            P = [(p[9], p[0], p[1]) for p in d["trk"] if int(p[10]) in VEH_ID]
        else:
            P = [(p[2], p[0], p[1]) for p in d["det"] if int(p[3]) in VEH_ID and p[2] >= thr]
        for s, x, y in sorted(P, reverse=True):
            dist = np.hypot(G[:, 0] - x, G[:, 1] - y)
            dist[used] = 1000000000.0
            j = int(np.argmin(dist))
            if dist[j] <= rad:
                used[j] = True
                hit.add((fi, fr["veh_idx"][j]))
    return hit


XE = np.linspace(math.log(1e-06), 0.0, 401)
XC = 0.5 * (XE[:-1] + XE[1:])


def stats(S):
    d = {}
    for t, y, sc in S:
        e = d.setdefault(sc, [np.zeros(400), np.zeros(400), 0.0, 0.0, 0.0])
        b = min(
            399, max(0, int(np.searchsorted(XE, math.log(min(max(t, 1e-06), 1.0)), side="right") - 1))
        )
        e[0][b] += 1
        e[1][b] += y
        if t >= 0.3:
            e[2] += 1
            e[3] += y
        if 0.003 <= t <= 0.3:
            e[4] += 1
    return d


def agg(st, scenes):
    n = np.zeros(400)
    s = np.zeros(400)
    nh = sh = nm = 0.0
    for sc in scenes:
        e = st[sc]
        n += e[0]
        s += e[1]
        nh += e[2]
        sh += e[3]
        nm += e[4]
    return (n, s, nh, sh, nm)


def fit_agg(n, s, nh, sh, starts=(math.log(0.02), math.log(0.2), math.log(0.002))):
    from scipy.optimize import least_squares

    if nh < 20:
        return (float("nan"), float("nan"), float("nan"))
    top = sh / nh
    m = n > 0
    x = XC[m]
    w = np.sqrt(n[m])
    yb = s[m] / n[m]
    best = None
    for x0 in starts:
        r = least_squares(
            lambda q: w * (top / (1 + np.exp(-q[1] * (x - q[0]))) - yb),
            [min(max(x0, math.log(0.0001)), 0.0), 1.5],
            bounds=([math.log(0.0001), 0.05], [0.0, 40.0]),
        )
        if best is None or r.cost < best.cost:
            best = r
    return (float(np.exp(best.x[0])), float(best.x[1]), float(top))


def series(objs, hits_clear, hits, V, dkey="d_obj", sel=None):
    out = []
    for r in objs:
        k = (r["f"], r["o"])
        if k not in hits_clear or (sel is not None and (not sel(r))):
            continue
        out.append((math.exp(-3.912 * r[dkey] / V), 1.0 if k in hits else 0.0, r["scene"]))
    return out


def boot_multi(ST, fn, seed, all_scenes):
    rng = np.random.default_rng(seed)
    out = []
    est = {k: fit_agg(*agg(st, [sc for sc in all_scenes if sc in st])[:4]) for k, st in ST.items()}
    for _ in range(NB):
        pick = [all_scenes[i] for i in rng.integers(0, len(all_scenes), len(all_scenes))]
        cur = {}
        for k, st in ST.items():
            x0 = math.log(est[k][0]) if est[k][0] == est[k][0] else math.log(0.02)
            cur[k] = fit_agg(*agg(st, [sc for sc in pick if sc in st])[:4], starts=(x0, math.log(0.02)))
        out.append(fn(cur))
    return (est, np.array(out, float))


def ci(x):
    x = x[np.isfinite(x)]
    return (
        [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [float("nan")] * 2
    )


def curve(S, edges=(1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.025, 0.0125, 0.006, 0.003, 0.0)):
    t = np.array([s[0] for s in S])
    y = np.array([s[1] for s in S])
    return [
        (
            float(y[(t < edges[i]) & (t >= edges[i + 1])].mean())
            if ((t < edges[i]) & (t >= edges[i + 1])).sum() >= 20
            else None,
            int(((t < edges[i]) & (t >= edges[i + 1])).sum()),
        )
        for i in range(len(edges) - 1)
    ]


def report_family(name, S, seed, rep, all_scenes):
    st = stats(S)
    est, b = boot_multi({name: st}, lambda cur: cur[name][0], seed, all_scenes)
    c, k, top = est[name]
    n = int(sum((e[4] for e in st.values())))
    n_sc = len({s[2] for s in S if 0.003 <= s[0] <= 0.3})
    gate = bool(n >= 300 and n_sc >= 15 and (top >= 0.5))
    rep[name] = {
        "c50": c,
        "ci": ci(b),
        "slope": k,
        "top": top,
        "n_pairs": len(S),
        "n_mid": n,
        "n_scene_mid": n_sc,
        "gate": gate,
        "curve": curve(S),
    }
    print(
        f"  {name} | c50_U {c:.4f} {np.round(ci(b), 4).tolist()}, slope {k:.2f}, upper asymptote {top:.3f} | {len(S)} eligible pairs ({n} with t between 0.003 and 0.3 across {n_sc} scenes){('' if gate else ' (eligibility check failed)')}",
        flush=True,
    )
    print(
        "     Retention by transmittance (1–0.5, 0.5–0.3, 0.3–0.2, 0.2–0.1, 0.1–0.05, 0.05–0.025, 0.025–0.0125, 0.0125–0.006, 0.006–0.003, <0.003)"
        + " ".join(("  — " if v is None else f"{v:.2f}" for v, _ in rep[name]["curve"])),
        flush=True,
    )
    return st


def load_det(d, cond):
    return json.load(open(d / f"det_{cond}.json"))


def cmd_partA(a):
    O = json.load(open(U / "objects.json"))
    objs, frames = (O["rows"], O["frames"])
    D = U / "sep"
    rep = {}
    hc = match(frames, load_det(D, "clear"))
    keys = {(r["f"], r["o"]) for r in objs}
    n_el = len(keys & hc)
    print(
        f"{len(objs)} object pairs, {n_el} clear-weather matches ({n_el / len(objs):.3f}), {len({r['scene'] for r in objs})} scenes",
        flush=True,
    )
    rep["n_objects"] = len(objs)
    rep["n_eligible"] = n_el
    H = {V: match(frames, load_det(D, f"synth_fog_v{V}")) for V in (40, 80, 150)}
    S = [x for V in (40, 80, 150) for x in series(objs, hc, H[V], V)]
    SC = sorted({r["scene"] for r in objs})
    print("Archived S runs pooled across 40, 80, and 150 m visibility")
    report_family("S", S, 2301, rep, SC)
    c = rep["S"]["c50"]
    rep["U1-3_preview"] = "similar" if 0.012 <= c <= 0.048 else "shorter" if c > 0.048 else "longer"
    print(f"Initial estimate c50_U(S) = {c:.4f} ({rep['U1-3_preview']}) | 10B text reference 0.0242")
    print("Additional measurements")
    for V in (40, 80, 150):
        report_family(f"S|V{V}", series(objs, hc, H[V], V), 2302 + V, rep, SC)
    for lo, hi in ((5, 15), (15, 25), (25, 35), (35, 50)):
        report_family(
            f"S|r{lo}-{hi}",
            [
                x
                for V in (40, 80, 150)
                for x in series(objs, hc, H[V], V, sel=lambda r: lo <= r["r"] < hi)
            ],
            2310 + lo,
            rep,
            SC,
        )
    report_family(
        "S|annotated distance",
        [x for V in (40, 80, 150) for x in series(objs, hc, H[V], V, dkey="d_cam")],
        2320,
        rep,
        SC,
    )
    report_family(
        "S|forward corridor",
        [
            x
            for V in (40, 80, 150)
            for x in series(objs, hc, H[V], V, sel=lambda r: abs(r["x"]) <= 2.5 and r["y"] > 0)
        ],
        2321,
        rep,
        SC,
    )
    report_family(
        "S|visibility ≥60%",
        [x for V in (40, 80, 150) for x in series(objs, hc, H[V], V, sel=lambda r: r["vis"] >= 3)],
        2322,
        rep,
        SC,
    )
    for thr in (0.2, 0.35):
        hcd = match(frames, load_det(D, "clear"), "det", thr)
        Hd = {V: match(frames, load_det(D, f"synth_fog_v{V}"), "det", thr) for V in (40, 80, 150)}
        report_family(
            f"S|detection threshold ≥{thr}",
            [x for V in (40, 80, 150) for x in series(objs, hcd, Hd[V], V)],
            2330 + int(thr * 100),
            rep,
            SC,
        )
    from PIL import Image

    tau = {}
    for V in (40, 150):
        Hv = match(frames, load_det(D, f"synth_veil_v{V}"))
        el = [r for r in objs if (r["f"], r["o"]) in hc]
        need = sorted({(r["f"], r["cam"]) for r in el})
        infos = None
        if not tau:
            infos = safe_load(COURT / "nuscenes_infos_temporal_val_court.pkl")["infos"]
            for f, cam in need:
                d = (
                    np.asarray(
                        Image.open(
                            COURT
                            / "depth_m"
                            / cam
                            / Path(infos[f]["cams"][cam]["data_path"]).name.replace(".jpg", ".png")
                        ),
                        dtype=np.float64,
                    )
                    / 100.0
                )
                tau[f, cam] = {v: float(np.exp(-(3.912 / v) * d).mean()) for v in (40, 150)}
        y = np.array([1.0 if (r["f"], r["o"]) in Hv else 0.0 for r in el])
        tv = np.array([tau[r["f"], r["cam"]][V] for r in el])
        yf = np.array([1.0 if (r["f"], r["o"]) in H[V] else 0.0 for r in el])
        rep[f"veil|V{V}"] = {
            "retention_veil": float(y.mean()),
            "retention_fog": float(yf.mean()),
            "tau_median": float(np.median(tv)),
            "n": len(el),
        }
        print(
            f"  Uniform veil at V {V} | retention {y.mean():.3f} (same pairs in depth-based fog {yf.mean():.3f}), median veil transmittance {np.median(tv):.3f}",
            flush=True,
        )
    (W / "u1_partA.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float))
    print("→", W / "u1_partA.json")


def l2_by_scene(frames, det):
    by = {d["token"]: d for d in det}
    acc = {}
    for fr in frames:
        d = by.get(fr["token"])
        if d is None or d.get("plan") is None or d.get("plan_gt") is None:
            continue
        if d.get("l2") is not None:
            e = np.asarray(d["l2"], float).reshape(-1)[:6]
        else:
            pl = np.asarray(d["plan"], float).reshape(-1, 2)[:6]
            g = np.asarray(d["plan_gt"], float)
            g = g.reshape(-1, g.shape[-1])[:6, :2]
            e = np.linalg.norm(pl - g, axis=1) * ~np.all(g == 0, axis=1)
        if len(e) < 6:
            continue
        acc.setdefault(fr["scene"], []).append(float(e.mean()))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def cmd_partB(a):
    from wV_loop_verdict import paired

    O = json.load(open(U / "objects.json"))
    objs, frames = (O["rows"], O["frames"])
    D = Path(a.dir) if a.dir else U / "new"
    rep = {}
    SC = sorted({r["scene"] for r in objs})
    VS = (20, 40, 80)
    FAM = ("S", "L", "LE")
    det_clear = load_det(D, "clear")
    hc = match(frames, det_clear)
    keys = {(r["f"], r["o"]) for r in objs}
    n_el = len(keys & hc)
    rep["n_objects"] = len(objs)
    rep["n_eligible"] = n_el
    print(f"{len(objs)} object pairs, {n_el} clear-weather matches ({n_el / len(objs):.3f})", flush=True)
    DET = {(f, V): load_det(D, f"fog{f}_v{V}") for f in FAM for V in VS}
    H = {k: match(frames, d) for k, d in DET.items()}
    if (U / "sep/det_clear.json").exists():
        hc9 = match(frames, load_det(U / "sep", "clear"))
        h9 = match(frames, load_det(U / "sep", "synth_fog_v40"))
        e9 = keys & hc9
        rep["retest"] = {
            "clear_new_given_sep": len(e9 & hc) / len(e9),
            "clear_identical": len([k for k in keys if (k in hc) == (k in hc9)]) / len(keys),
            "v40_identical": len([k for k in keys if (k in H["S", 40]) == (k in h9)]) / len(keys),
            "trk_boxes": {
                "clear_sep": sum((len(d["trk"]) for d in load_det(U / "sep", "clear"))),
                "clear_new": sum((len(d["trk"]) for d in det_clear)),
                "v40_sep": sum((len(d["trk"]) for d in load_det(U / "sep", "synth_fog_v40"))),
                "v40_new": sum((len(d["trk"]) for d in DET["S", 40])),
            },
        }
        print(
            f"Repeatability | fraction of archived clear matches retained {rep['retest']['clear_new_given_sep']:.4f} | agreement in clear weather {rep['retest']['clear_identical']:.4f} and S at 40 m {rep['retest']['v40_identical']:.4f} | total tracked boxes {rep['retest']['trk_boxes']}",
            flush=True,
        )
    SER = {f: [x for V in VS for x in series(objs, hc, H[f, V], V)] for f in FAM}
    ST = {}
    for i, f in enumerate(FAM):
        ST[f] = report_family(f, SER[f], 2401 + i, rep, SC)
    est, bR = boot_multi(
        ST,
        lambda cur: (cur["L"][0] / cur["S"][0], cur["LE"][0] / cur["L"][0], cur["LE"][0] / cur["S"][0]),
        2410,
        SC,
    )
    R = {
        "L/S": est["L"][0] / est["S"][0],
        "LE/L": est["LE"][0] / est["L"][0],
        "LE/S": est["LE"][0] / est["S"][0],
    }
    C = {k: ci(bR[:, i]) for i, k in enumerate(("L/S", "LE/L", "LE/S"))}
    g = {f: rep[f]["gate"] for f in FAM}
    rep["U1-1"] = {
        "ratio": R["L/S"],
        "ci": C["L/S"],
        "pass": bool(C["L/S"][0] > 1.2) if g["S"] and g["L"] else None,
    }
    rep["U1-2"] = {
        "ratio": R["LE/L"],
        "ci": C["LE/L"],
        "pass": bool(C["LE/L"][1] < 1) if g["L"] and g["LE"] else None,
    }
    c = rep["S"]["c50"]
    rep["U1-3"] = {
        "c50": c,
        "reading": ("similar" if 0.012 <= c <= 0.048 else "shorter" if c > 0.048 else "longer")
        if g["S"]
        else None,
    }
    rep["LE/S"] = {"ratio": R["LE/S"], "ci": C["LE/S"]}
    vd = lambda x: "not evaluated (eligibility check failed)" if x is None else "pass" if x else "fail"
    print(
        f"c50_U(L)/c50_U(S) = {R['L/S']:.2f} [{C['L/S'][0]:.2f}, {C['L/S'][1]:.2f}] ({vd(rep['U1-1']['pass'])}) | 10B text 1.56, question answering 1.69, A2 1.54"
    )
    print(
        f"c50_U(LE)/c50_U(L) = {R['LE/L']:.2f} [{C['LE/L'][0]:.2f}, {C['LE/L'][1]:.2f}] ({vd(rep['U1-2']['pass'])}) | 10B text 0.73, question answering 0.79"
    )
    print(
        f"c50_U(S) = {c:.4f} ({rep['U1-3']['reading']}) | 10B text 0.0242 | LE/S = {R['LE/S']:.2f} [{C['LE/S'][0]:.2f}, {C['LE/S'][1]:.2f}]",
        flush=True,
    )
    print("Additional measurements")
    for V in VS:
        STv = {f: stats(series(objs, hc, H[f, V], V)) for f in FAM}
        e, b = boot_multi(
            STv, lambda cur: (cur["L"][0] / cur["S"][0], cur["LE"][0] / cur["L"][0]), 2420 + V, SC
        )
        rep[f"byV|{V}"] = {
            "c50": {f: e[f][0] for f in FAM},
            "top": {f: e[f][2] for f in FAM},
            "L/S": [e["L"][0] / e["S"][0]] + ci(b[:, 0]),
            "LE/L": [e["LE"][0] / e["L"][0]] + ci(b[:, 1]),
            "ret": {f: float(np.mean([x[1] for x in series(objs, hc, H[f, V], V)])) for f in FAM},
        }
        q = rep[f"byV|{V}"]
        print(
            f"  V {V} | c50_U values S {q['c50']['S']:.4f} L {q['c50']['L']:.4f} LE {q['c50']['LE']:.4f} | L/S {q['L/S'][0]:.2f} [{q['L/S'][1]:.2f}, {q['L/S'][2]:.2f}] | LE/L {q['LE/L'][0]:.2f} [{q['LE/L'][1]:.2f}, {q['LE/L'][2]:.2f}] | retention among eligible pairs S {q['ret']['S']:.3f} L {q['ret']['L']:.3f} LE {q['ret']['LE']:.3f}",
            flush=True,
        )

    def variant(name, mk, seed):
        STv = {f: stats(mk(f)) for f in FAM}
        e, b = boot_multi(
            STv, lambda cur: (cur["L"][0] / cur["S"][0], cur["LE"][0] / cur["L"][0]), seed, SC
        )
        rep[name] = {
            "c50": {f: e[f][0] for f in FAM},
            "top": {f: e[f][2] for f in FAM},
            "n_mid": {f: int(sum((x[4] for x in STv[f].values()))) for f in FAM},
            "L/S": [e["L"][0] / e["S"][0]] + ci(b[:, 0]),
            "LE/L": [e["LE"][0] / e["L"][0]] + ci(b[:, 1]),
        }
        q = rep[name]
        print(
            f"  {name} | c50_U values S {q['c50']['S']:.4f} L {q['c50']['L']:.4f} LE {q['c50']['LE']:.4f} ({q['n_mid']['S']} midrange pairs) | L/S {q['L/S'][0]:.2f} [{q['L/S'][1]:.2f}, {q['L/S'][2]:.2f}] | LE/L {q['LE/L'][0]:.2f} [{q['LE/L'][1]:.2f}, {q['LE/L'][2]:.2f}]",
            flush=True,
        )

    for lo, hi in ((5, 15), (15, 25), (25, 35), (35, 50)):
        variant(
            f"distance {lo}–{hi} m",
            lambda f: [
                x for V in VS for x in series(objs, hc, H[f, V], V, sel=lambda r: lo <= r["r"] < hi)
            ],
            2430 + lo,
        )
    variant(
        "annotated distance", lambda f: [x for V in VS for x in series(objs, hc, H[f, V], V, dkey="d_cam")], 2440
    )
    variant(
        "forward corridor",
        lambda f: [
            x
            for V in VS
            for x in series(objs, hc, H[f, V], V, sel=lambda r: abs(r["x"]) <= 2.5 and r["y"] > 0)
        ],
        2441,
    )
    variant(
        "visibility ≥60%",
        lambda f: [x for V in VS for x in series(objs, hc, H[f, V], V, sel=lambda r: r["vis"] >= 3)],
        2442,
    )
    for thr in (0.2, 0.35):
        hcd = match(frames, det_clear, "det", thr)
        Hd = {k: match(frames, d, "det", thr) for k, d in DET.items()}
        variant(
            f"detection threshold ≥{thr}",
            lambda f: [x for V in VS for x in series(objs, hcd, Hd[f, V], V)],
            2450 + int(thr * 100),
        )
    hc4 = match(frames, det_clear, rad=4.0)
    H4 = {k: match(frames, d, rad=4.0) for k, d in DET.items()}
    variant("Post hoc comparison with a 4 m matching radius", lambda f: [x for V in VS for x in series(objs, hc4, H4[f, V], V)], 2460)
    L2 = {
        "clear": l2_by_scene(frames, det_clear),
        **{f"{f}_v{V}": l2_by_scene(frames, DET[f, V]) for f in FAM for V in VS},
    }
    sc = sorted(set.intersection(*[set(v) for v in L2.values()]))
    rep["plan"] = {
        "n_scene": len(sc),
        "mean": {k: float(np.mean([v[s_] for s_ in sc])) for k, v in L2.items()},
    }
    print(
        f"  3 s planning L2 error (mean over {len(sc)} scenes) | clear {rep['plan']['mean']['clear']:.3f} | "
        + ";".join(
            (
                f"V {V}:S {rep['plan']['mean'][f'S_v{V}']:.3f} L {rep['plan']['mean'][f'L_v{V}']:.3f} LE {rep['plan']['mean'][f'LE_v{V}']:.3f}"
                for V in VS
            )
        )
    )
    for V in VS:
        for x, y in (("L", "S"), ("LE", "L")):
            r = paired(np.array([L2[f"{x}_v{V}"][s_] - L2[f"{y}_v{V}"][s_] for s_ in sc]))
            rep["plan"][f"{x}-{y}|V{V}"] = {
                k: r[k] for k in ("mean", "p_wilcoxon", "p_perm", "mde", "n", "sig")
            }
            print(
                f"     V {V} | {x} − {y} = {r['mean']:+.3f} (W {r['p_wilcoxon']:.2g}, permutation {r['p_perm']:.2g}, MDE {r['mde']:.3f}){(' significant' if r['sig'] else '')}"
            )
    dst = Path(a.out) if a.out else W / "u1_partB.json"
    dst.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float))
    print("→", dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["objects", "partA", "partB"])
    ap.add_argument("--dir", default=None, help="Dir")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    {"objects": cmd_objects, "partA": cmd_partA, "partB": cmd_partB}[a.cmd](a)


if __name__ == "__main__":
    main()
