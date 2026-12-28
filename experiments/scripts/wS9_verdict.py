import collections
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wS9_common as C

LINE_CR_ZERO = 0.02
LINE_CC_ZERO = 0.02


def vkey(V):
    return "clear" if V is None else f"{V:g}"


def cells(rows, key, V, metric):
    rs = [r for r in rows if r["key"] == key and r["V"] == V]
    if not rs:
        return None
    if key in ("HUMAN", "B0"):
        return float(rs[0][metric])
    d = collections.defaultdict(dict)
    for r in rs:
        val = r[metric]
        d[r["scene"]][r["seed"]] = np.nan if val is None else float(val)
    return dict(d)


def _arm(X, scenes):
    if isinstance(X, float):
        return None
    m = np.array([len(X[sc]) for sc in scenes])
    arr = np.full((len(scenes), m.max()), np.nan)
    for i, sc in enumerate(scenes):
        for j, sd in enumerate(sorted(X[sc])):
            arr[i, j] = X[sc][sd]
    return (arr, m)


def _resample_mean(arr, m, sc, rng):
    nb, n = sc.shape
    mm = arr.shape[1]
    msel = m[sc]
    j = np.floor(rng.random((nb, n, mm)) * msel[..., None]).astype(int)
    vals = arr[sc[..., None], j]
    mask = (np.arange(mm)[None, None, :] < msel[..., None]) & np.isfinite(vals)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(mask, vals, 0.0).sum(-1) / mask.sum(-1)


def boot_diff(A, B, rng, nboot=C.N_BOOT):
    if isinstance(A, float) and isinstance(B, float):
        return (A - B, A - B, A - B, 0)
    scenes = (
        sorted(set(A) & set(B))
        if isinstance(A, dict) and isinstance(B, dict)
        else sorted(A if isinstance(A, dict) else B)
    )
    if not scenes:
        return (np.nan,) * 3 + (0,)
    n = len(scenes)
    paired = (
        isinstance(A, dict)
        and isinstance(B, dict)
        and all((set(A[sc]) == set(B[sc]) and len(A[sc]) > 1 for sc in scenes))
    )
    sc = rng.integers(0, n, size=(nboot, n))
    with np.errstate(invalid="ignore"):
        if paired:
            D = {s_: {sd: A[s_][sd] - B[s_][sd] for sd in A[s_]} for s_ in scenes}
            arr, m = _arm(D, scenes)
            point = float(np.nanmean(np.nanmean(arr, axis=1)))
            reps = np.nanmean(_resample_mean(arr, m, sc, rng), axis=1)
        else:

            def side(X):
                a = _arm(X, scenes)
                if a is None:
                    return (float(X), np.full((nboot, n), float(X)))
                arr, m = a
                return (np.nanmean(arr, axis=1), _resample_mean(arr, m, sc, rng))

            pa, ra = side(A)
            pb, rb = side(B)
            point = float(np.nanmean(np.asarray(pa) - np.asarray(pb)))
            reps = np.nanmean(ra - rb, axis=1)
    lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    return (point, float(lo), float(hi), n)


def boot_level(A, rng, nboot=C.N_BOOT):
    if isinstance(A, float):
        return (A, A, A, 0)
    return boot_diff(A, 0.0, rng, nboot)


def boot_ratio(A, B, rng, nboot=C.N_BOOT):
    scenes = sorted(set(A) & set(B))
    if not scenes:
        return (np.nan, np.nan, np.nan, 0, np.nan, np.nan)
    n = len(scenes)
    sc = rng.integers(0, n, size=(nboot, n))
    arrA, mA = _arm(A, scenes)
    arrB, mB = _arm(B, scenes)
    ra = np.nanmean(_resample_mean(arrA, mA, sc, rng), axis=1)
    rb = np.nanmean(_resample_mean(arrB, mB, sc, rng), axis=1)
    pa = float(np.nanmean(np.nanmean(arrA, axis=1)))
    pb = float(np.nanmean(np.nanmean(arrB, axis=1)))
    with np.errstate(divide="ignore", invalid="ignore"):
        rr = np.where(rb > 0, ra / np.where(rb > 0, rb, 1.0), np.where(ra > 0, np.inf, 1.0))
    point = pa / pb if pb > 0 else np.inf if pa > 0 else 1.0
    lo, hi = np.percentile(rr, [2.5, 97.5])
    return (float(point), float(lo), float(hi), n, pa, pb)


def three_way_ratio(point, lo, hi, pa, pb):
    e_lo, e_hi = C.EQUIV_RATIO
    if pa == 0 and pb == 0:
        return "equivalent (no conflicts in either group)"
    if hi < e_lo:
        return "below"
    if lo > e_hi:
        return "above"
    if lo >= e_lo and hi <= e_hi:
        return "equivalent"
    return f"inconclusive (estimate {point:.2f})"


def verdict(rows, report_rows=None):
    rng = np.random.default_rng(C.BOOT_SEED)
    res = {"comparisons": {}, "levels": {}, "criteria": {}}
    lines = []

    def cmp(name, ka, kb, V, metric="CR", rws=None, scenes=None):
        rws = rows if rws is None else rws
        A, B = (cells(rws, ka, V, metric), cells(rws, kb, V, metric))
        if A is None or B is None:
            return None
        if scenes is not None:
            A = {k: v for k, v in A.items() if k in scenes} if isinstance(A, dict) else A
            B = {k: v for k, v in B.items() if k in scenes} if isinstance(B, dict) else B
        p, lo, hi, n = boot_diff(A, B, rng)
        res["comparisons"][f"{name}|{vkey(V)}|{metric}"] = dict(point=p, lo=lo, hi=hi, n_scenes=n)
        lines.append(f"  {name} V={vkey(V)} {metric}: {p:+.4f} [{lo:+.4f}, {hi:+.4f}] ({n} scenes)")
        return (p, lo, hi)

    def clamp_level(V):
        A = cells(rows, "CLAMP", V, "CR")
        B = cells(rows, "CLAMP", V, "CC")
        if A is None:
            return None
        pa, la, ha, n = boot_level(A, rng)
        pb, lb, hb, _ = boot_level(B, rng)
        res["levels"][f"CLAMP|{vkey(V)}|CR"] = dict(point=pa, lo=la, hi=ha)
        res["levels"][f"CLAMP|{vkey(V)}|CC"] = dict(point=pb, lo=lb, hi=hb)
        r = (
            "no conflicts"
            if ha <= LINE_CR_ZERO and hb <= LINE_CC_ZERO
            else "conflicts observed"
            if la > LINE_CR_ZERO
            else "inconclusive"
        )
        lines.append(
            f"  CLAMP V={vkey(V)}:CR {pa:.4f} [{la:.4f}, {ha:.4f}],CC {pb:.4f} [{lb:.4f}, {hb:.4f}] → {r}"
        )
        return r

    o40 = [r for r in rows if r["key"] == "ORIG" and r["V"] == 40.0]
    nfol = [int(r.get("n_followers") or C.K_PLATOON * C.N_FOLLOW) for r in o40]
    ncf = [
        int(r["n_conflict"])
        if r.get("n_conflict") is not None
        else int(round((r.get("CR") or 0.0) * nf))
        for r, nf in zip(o40, nfol)
    ]
    events40 = int(sum(ncf))
    pooled40 = events40 / sum(nfol) if nfol else 0.0
    gate40 = bool(o40) and pooled40 >= C.GATE40_CR and (events40 >= C.GATE40_EVENTS)
    res["gate40"] = gate40
    res["gate40_detail"] = dict(
        orig_runs=len(o40),
        events=events40,
        pooled_CR=pooled40,
        line_CR=C.GATE40_CR,
        line_events=C.GATE40_EVENTS,
    )
    judged = [20.0, 40.0] if gate40 else [20.0]
    lines.append(
        f"Visibility {', '.join((vkey(V) + ' m' for V in judged))}. ORIG at 40 m: {len(o40)} runs, {events40} conflicts, pooled rate {pooled40:.4f}. Minimum rate {C.GATE40_CR} and minimum event count {C.GATE40_EVENTS}"
    )
    lines.append("Conflict rate difference between ORIG and each alternative")
    ok = {}
    for V in judged:
        ms = ("CLAMP", "GOV", "HUMAN") if V == 20.0 else ("CLAMP", "HUMAN")
        cs = [cmp(f"ORIG-{m}", "ORIG", m, V) for m in ms]
        ok[V] = all((c is not None and c[1] > 0 for c in cs))
    res["criteria"]["P9-1"] = (
        "pass"
        if all(ok.values())
        else "partial (20 m only)"
        if ok.get(20.0)
        else "partial (40 m only)"
        if ok.get(40.0)
        else "fail"
    )
    lines.append("CLAMP conflict rate and rear-end collision count (upper interval limit 0.02)")
    p92 = {vkey(V): clamp_level(V) for V in judged}
    if not gate40:
        p92["40"] = "descriptive only (insufficient events)"
    res["criteria"]["P9-2"] = p92
    res["criteria"]["P9-2_overall"] = (
        "pass" if all((p92[vkey(V)] == "no conflicts" for V in judged)) else "fail"
    )
    lines.append("Conflict rate difference, ORIG minus GOV at 20 m")
    c = cmp("ORIG-GOV", "ORIG", "GOV", 20.0)
    cmp("ORIG-GOV", "ORIG", "GOV", 20.0, "CC")
    res["criteria"]["P9-3"] = "pass" if c is not None and c[1] > 0 else "fail"
    lines.append("Conflict rate difference, GOV minus HUMAN at 20 m")
    c = cmp("GOV-HUMAN", "GOV", "HUMAN", 20.0)
    res["criteria"]["P9-4"] = (
        None
        if c is None
        else "below the reference human leader"
        if c[2] < 0
        else "above the reference human leader"
        if c[1] > 0
        else "equivalent"
    )
    lines.append("LB/ORIG conflict rate ratio at 20 m (equivalence bounds 0.8 and 1.25)")
    A, B = (cells(rows, "LB", 20.0, "CR"), cells(rows, "ORIG", 20.0, "CR"))
    if A is None or B is None:
        res["criteria"]["P9-5"] = "not run"
    else:
        pt, lo, hi, n, pa, pb = boot_ratio(A, B, rng)
        res["comparisons"]["LB/ORIG|20|CR_ratio"] = dict(
            point=pt, lo=lo, hi=hi, n_scenes=n, lb=pa, orig=pb
        )
        lines.append(
            f"  LB/ORIG at 20 m: ratio {pt:.3f} [{lo:.3f}, {hi:.3f}] ({n} scenes, LB {pa:.4f}, ORIG {pb:.4f})"
        )
        res["criteria"]["P9-5"] = three_way_ratio(pt, lo, hi, pa, pb)
        cmp("LB-ORIG", "LB", "ORIG", 20.0)
        cmp("LB-ORIG", "LB", "ORIG", 20.0, "CC")
    lines.append("Conflict rate difference, ORIG8_H minus GOV_H on four scenes excluded from calibration at 20 m")
    if report_rows is None:
        res["criteria"]["P9-6"] = "not run (missing run_report_main.jsonl)"
    else:
        c = cmp("ORIG8_H-GOV_H", "ORIG8_H", "GOV_H", 20.0, rws=report_rows, scenes=set(C.P96_SCENES))
        res["criteria"]["P9-6"] = "not run" if c is None else "pass" if c[1] > 0 else "fail"
        cmp(
            "ORIG8_H-GOV_H including scene-0071",
            "ORIG8_H",
            "GOV_H",
            20.0,
            rws=report_rows,
            scenes=set(C.P96_SCENES) | {"scene-0071"},
        )
    lines.append(
        "Descriptive results at 10 and 14 m using the lowest observed speed band. See speed_scaled for extrapolated speeds."
    )
    for V in (14.0, 10.0):
        for m in ("CLAMP", "GOV", "HUMAN"):
            cmp(f"ORIG-{m}", "ORIG", m, V)
        cmp("GOV-HUMAN", "GOV", "HUMAN", V)
        cmp("LB-ORIG", "LB", "ORIG", V)
        clamp_level(V)
    lines.append(
        "Rear-end collisions, first-follower conflicts, speed differences and time to collision at first detection by visibility"
    )
    for V in (40.0, 20.0, 14.0, 10.0):
        for m in ("CLAMP", "GOV", "HUMAN", "LB"):
            for met in ("CC", "C1", "DV1", "DV_all", "TTCP_all"):
                cmp(f"ORIG-{m}", "ORIG", m, V, met)
    lines.append("Conflict rates for the first follower and followers 2 to 10")
    for V in (40.0, 20.0, 14.0, 10.0):
        for k in ("ORIG", "CLAMP", "GOV", "HUMAN", "LB", "B0"):
            rs = [r for r in rows if r["key"] == k and r["V"] == V and r.get("CR_pos")]
            if rs:
                c1 = float(np.mean([r["CR_pos"][0] for r in rs]))
                tail = float(np.mean([r["CR_tail"] for r in rs]))
                res["levels"][f"{k}|{vkey(V)}|chain"] = dict(first=c1, tail=tail)
                lines.append(f"  {k} V={vkey(V)}: first follower {c1:.3f}, followers 2 to 10 {tail:.3f}")
    lines.append("Speed relative to the CL-G3 limit over 4 to 8 s (count above 1.05)")
    for k in ("ORIG", "CLAMP", "GOV", "HUMAN", "LB"):
        for V in (20.0, 10.0):
            rs = [r for r in rows if r["key"] == k and r["V"] == V and (r.get("rho") is not None)]
            if rs:
                rh = [r["rho"] for r in rs]
                res["levels"][f"{k}|{vkey(V)}|rho"] = dict(
                    mean=float(np.mean(rh)), n_over=int(sum((x > 1.05 for x in rh))), n=len(rh)
                )
                lines.append(
                    f"  {k} V={vkey(V)}: mean ratio {np.mean(rh):.2f}, above 1.05 in {sum((x > 1.05 for x in rh))}/{len(rh)} runs"
                )
    return (res, lines)
