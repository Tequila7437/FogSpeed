"""Sensitivity to dependence between driver sight distance and reaction time.

Run python3 -m fogspeed.driver_dependence. Use --simulate to regenerate all
contacts with the recorded vehicle trajectories and the two sets of drivers.
"""

import argparse
from functools import lru_cache
import gzip
import json
import math
from statistics import NormalDist

import numpy as np

from . import alert, budget, capture, contact_curve, early_estimate as data
from . import following_law, roads
from .braking_traffic import encode, decode

FILE = budget.co.RESULTS / "driver_dependence.jsonl.gz"
GROUPS = ("realtime", "dense", "transfer")
ORDERS = ("original", "short_slow", "short_fast")
MODES = ("wait", "start", "conservative")
SEED = 2026123002


def source(group):
    if group not in GROUPS:
        raise ValueError("Unknown comparison")
    return "PandaSet" if group == "transfer" else "nuScenes"


def conservative(visibility):
    """Cover the 99.5th percentile of response time at the minimum sight distance."""
    c = budget.simulator().C
    closest = (c.KAPPA_HUMAN - c.Z_TRUNC * c.KAPPA_HUMAN_SD) * c.mor(visibility)
    delay = math.exp(c.TAU_LN_MU + c.TAU_LN_SIG * NormalDist().inv_cdf(0.995))
    a = c.A_SSD
    return min(10.0, math.sqrt((a * delay) ** 2 + 2 * a * closest) - a * delay)


def allocate(sight, delay, order):
    if sight.shape != delay.shape or np.unique(sight).size != sight.size:
        raise ValueError("Expected unambiguous sight distance ranks")
    if order not in ORDERS:
        raise ValueError("Unknown driver order")
    if order == "original":
        return delay.copy()
    ascending = np.argsort(sight.ravel())
    ranked = np.sort(delay.ravel())
    t = np.empty_like(ranked)
    t[ascending] = ranked[::-1] if order == "short_slow" else ranked
    return t.reshape(sight.shape)


@lru_cache(None)
def initial(city, v, order):
    ref, model, x, u = budget.population(city, v)
    delay = allocate(ref["rvis"], ref["tau"], order)
    if not np.array_equal(np.sort(delay.ravel()), np.sort(ref["tau"].ravel())):
        raise ValueError("Reaction times changed")
    fp = dict(ref, tau=delay)
    start = model["s0"] + model["T"] * fp["v0"]
    pos, vel, d = budget.simulator().D.warmup(fp, model, start, fp["v0"].copy())
    if d["n_warm_crash"] or d["n_warm_lead_crash"] or d["t_warm_run"] != 100.0:
        raise ValueError("Invalid 100 s warm-up")
    if order == "original" and (not np.array_equal(x, pos) or not np.array_equal(vel, u)):
        raise ValueError("Changed start in the original sample")
    return fp, model, pos, vel


def speed(fp, v, mode):
    cap = conservative(v) if mode == "conservative" else budget.limit(v, 10)
    return np.minimum(fp["v0"], cap)


def margins(city, v):
    out = dict(n=2000, original=budget.limit(v, 10), conservative=conservative(v), orders={})
    for name in ORDERS:
        fp = initial(city, v, name)[0]
        short = {}
        for case in ("start", "conservative"):
            target = speed(fp, v, case)
            need = target * fp["tau"] + target**2 / (2.0 * budget.simulator().C.A_SSD)
            short[case] = int(np.count_nonzero(need > fp["rvis"]))
        out["orders"][name] = short
    return out


def simulate(r, group):
    result = dict(group=group, **{k: r[k] for k in data.FIELDS})
    if not budget.co.accepted(r):
        return result
    v = int(r["fog"][-2:])
    onset = alert.step("report_time", r["report"])
    image = capture.trigger(r["report"], 0) if group != "transfer" else None
    track = following_law.lead_path(r)
    for order in ORDERS:
        fp, law, x, u = initial(source(group), v, order)
        outcomes = {}
        for mode in MODES:
            cap = speed(fp, v, mode)
            hit, _, path = alert.integrate(
                track, fp, law, x, u, cap, onset if mode == "wait" else 0, True
            )
            observed = dict(strike=encode(hit), meters=float((path[159][0] - x).mean()))
            if mode == "wait" and image is not None:
                ticks, _ = contact_curve.events(path, track[2], law["L"])
                if not np.array_equal(hit, ticks > 0):
                    raise ValueError("First contact and trajectory disagree")
                observed["by_image"] = encode((ticks > 0) & (ticks <= image))
            outcomes[mode] = observed
            del path
        result[order] = outcomes
    return result


def key(row):
    return (row["group"], data.case(row))


def check(row, ref):
    if key(row) != key(ref) or (("original" in row) != ("start" in ref)):
        raise ValueError("Unpaired row or qualifying stop")
    active = "original" in row
    if set(row) != {"group", *data.FIELDS, *(ORDERS if active else ())}:
        raise ValueError("Incomplete set of driver pairings")
    if not active:
        return
    for order in ORDERS:
        group = row[order]
        if set(group) != set(MODES):
            raise ValueError("Missing condition")
        for k, z in group.items():
            by_image = k == "wait" and row["group"] != "transfer"
            if (
                set(z) != {"meters", "strike", *(["by_image"] if by_image else [])}
                or not 0 < z["meters"] < 100
            ):
                raise ValueError("Invalid recorded distance")
            hit = decode(z["strike"])
            if by_image and (row["report"] is None or np.any(decode(z["by_image"]) & ~hit)):
                raise ValueError("Inconsistent contact time")
            if order == "original" and k in ("wait", "start"):
                if ref[k]["hit"] != z["strike"] or abs(ref[k]["meters"] - z["meters"]) > 1.0e-8:
                    raise ValueError("Could not reproduce the reference outcome")


def summarize(items, resample=False):
    rows = [r for r in items if "original" in r]
    total, live = len(items) * 200, len(rows) * 200
    out = dict(pairs=total, replays=live)
    if not live:
        return out
    for order in ORDERS:
        g = [q[order] for q in rows]
        rec = {}
        for mode in MODES:
            hits = sum(int(z[mode]["strike"], 16).bit_count() for z in g)
            rec[mode] = dict(
                contact=hits,
                successes=live - hits,
                meters=math.fsum(z[mode]["meters"] for z in g) / len(g),
            )
        rec["gain"] = 100 * (rec["wait"]["contact"] - rec["start"]["contact"]) / total
        if "by_image" in g[0]["wait"]:
            count = sum(int(z["wait"]["by_image"], 16).bit_count() for z in g)
            rec.update(
                by_image=count,
                max_image=live - count,
                excess=100 * (count - rec["start"]["contact"]) / total,
            )
        if resample:
            groups = roads.units(budget.co.NUSCENES, "log")[0]
            index = {s: i for i, gp in enumerate(groups) for s in gp}
            diff = np.zeros((6, 200, 2), float)
            n = np.zeros(6, int)
            for z in items:
                j = index[z["street"]]
                n[j] += 1
                if "original" in z:
                    o = z[order]
                    diff[j, :, 0] += decode(o["wait"]["strike"])
                    diff[j, :, 1] += decode(o["wait"]["by_image"])
                    diff[j] -= decode(o["start"]["strike"])[:, None]
            rng = np.random.default_rng(SEED)
            w = rng.multinomial(6, [1 / 6] * 6, size=10000)
            p = rng.multinomial(200, [1 / 200] * 200, size=10000)
            for k, metric in enumerate(("gain", "excess")):
                deltas = np.sum((w @ diff[:, :, k]) * p, axis=1) / (2.0 * (w @ n))
                rec[metric + "_interval"] = np.percentile(deltas, [2.5, 97.5]).tolist()
                rec[metric + "_blocks"] = diff[:, :, k].sum(1).astype(int).tolist()
        out[order] = rec
    return out


def runs(group, model, records, dense):
    return data.trials(group, records, model, dense)


def report(rows, regenerate=False):
    ref = {key(z): z for z in data.read() if z["group"] in GROUPS}
    if len(rows) != 620 or len(ref) != 620 or set(map(key, rows)) != set(ref):
        raise ValueError("Expected the three complete matched groups")
    if regenerate:
        records = budget.co.read()
        extra = data.dense.read()
        drives = {
            (g, data.case(r)): r
            for m in budget.co.POLICIES
            for g in GROUPS
            for r in runs(g, m, records, extra)
        }
        if set(drives) != set(ref):
            raise ValueError("Unmatched primary records")
    for z in rows:
        check(z, ref[key(z)])
        if regenerate:
            q = simulate(drives[key(z)], z["group"])
            check(q, ref[key(z)])
            if "original" in q:
                for order in ORDERS:
                    for mode in MODES:
                        a = q[order][mode].copy()
                        b = z[order][mode].copy()
                        if abs(a.pop("meters") - b.pop("meters")) > 1.0e-8 or a != b:
                            raise ValueError("Reproduction mismatch")
    result = {}
    for g in GROUPS:
        cases = [z for z in rows if z["group"] == g]
        m = {p: summarize([q for q in cases if q["policy"] == p]) for p in budget.co.POLICIES}
        m["all"] = summarize(cases, g == "realtime")
        m["stopping"] = {
            str(v): margins(source(g), v) for v in sorted({int(r["fog"][-2:]) for r in cases})
        }
        result[g] = m
    return result


def read():
    with gzip.open(FILE, "rt") as src:
        return [json.loads(line) for line in src]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true")
    print(json.dumps(report(read(), parser.parse_args().simulate), indent=2, allow_nan=False))
