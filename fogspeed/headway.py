"""Replay early and delayed speed advice with alternative desired headways.

Use python -m fogspeed.headway to read the counts, or add --simulate to replay
the trajectories. The lane measurements come from White and Jeffery, TRRL
Laboratory Report 958, Table 3. The clear-weather share sets the median desired headway only.
"""

import argparse
from functools import lru_cache
import gzip
import json
import math
from statistics import NormalDist
import numpy as np

from . import alert as a, alert_times, roads


FILE = a.co.RESULTS / "headway.jsonl.gz"
LEVELS = ("reference", "33", "42", "14")
TIMES = ("report_time", "start")
KEYS = (*a.ff.FIELDS, "report")
FULL = (1 << 200) - 1


def median(level):
    if level not in LEVELS:
        raise ValueError("Unknown time headway distribution")
    if level == "reference":
        return 2.13
    quantile = NormalDist().inv_cdf(int(level) / 100.0)
    return (2.0 - 2.0 / 6.642) * math.exp(-0.676 * quantile)


@lru_cache(None)
def initial(visibility, level):
    fp, old, x0, v0 = a.pt.population(0, visibility)
    sim = a.pt.ba.b.simulator()
    if old["s0"] != 2.0 or sim.D.T_MED != 2.13 or sim.D.T_SIG_LN != 0.676:
        raise ValueError("Unexpected equilibrium parameters")
    ratio = median(level) / sim.D.T_MED
    law = dict(old, T=ratio * old["T"])
    gaps = law["s0"] + fp["v0"] * law["T"]
    x, v, check = sim.D.warmup(fp, law, gaps, fp["v0"].copy())
    if check["n_warm_crash"] or check["n_warm_lead_crash"] or check["t_warm_run"] != 100:
        raise ValueError("Unstable start")
    if level == "reference" and not (np.array_equal(x, x0) and np.array_equal(v, v0)):
        raise ValueError("Reference state changed")
    last = np.column_stack((np.zeros(len(x)), x[:, :-1])) - x - law["L"]
    if np.min(last) <= 0 or x.shape != (200, 10):
        raise ValueError("Overlapping vehicles or missing drivers")
    counts = [int(np.sum(gaps < 2.0 * fp["v0"])), int(np.sum(last < 2.0 * v))]
    return fp, law, x, v, counts


def replay(r, level):
    item = {k: r[k] for k in KEYS}
    if not a.pt.ba.b.accepted(r):
        return item
    vis = int(r["fog"][-2:])
    fp, law, x, u, _ = initial(vis, level)
    cap = a.pt.ba.parameters(fp, vis, "ten")["v0"]
    speeds = np.r_[r["v"], r["final_speed"], 0.0]
    track = a.pt.ba.b.simulator().S.leader_track(np.arange(len(speeds)) * 0.1, speeds)
    report = a.step("report_time", item["report"])
    if report is None:
        raise ValueError("Missing report for a qualifying stop")
    for mode in TIMES:
        hits, conflicts, path = a.integrate(track, fp, law, x, u, cap, a.step(mode, item["report"]), True)
        tick = alert_times.first_tick(path, track[2], law["L"])
        if not np.array_equal(tick > 0, hits):
            raise ValueError("Contact flag and measured gap disagree")
        item[mode] = dict(
            any_contact=a.bt.encode(hits),
            immediate=a.bt.encode(conflicts),
            by_report=a.bt.encode(hits & (tick <= report)),
        )
        del path
    return item


def count(rows):
    out = dict(
        pairs=200 * len(rows), qualifying=0, at_report=0, at_start=0, by_report_wait=0, by_report_early=0
    )
    for r in rows:
        if set(r) == set(KEYS):
            continue
        if set(r) != set(KEYS) | set(TIMES):
            raise ValueError("Incomplete timing pair")
        out["qualifying"] += 1
        for k, a1, a2 in zip(TIMES, ("at_report", "at_start"), ("by_report_wait", "by_report_early")):
            event = r[k]
            if set(event) != {"any_contact", "by_report", "immediate"}:
                raise ValueError("Incorrect event fields")
            if any(len(z) != 50 or not 0 <= int(z, 16) <= FULL for z in event.values()):
                raise ValueError("Incomplete platoon mask")
            total = int(event["any_contact"], 16)
            prior = int(event["by_report"], 16)
            if prior & ~total:
                raise ValueError("Early contact missing from full trajectory")
            out[a1] += 200 - total.bit_count()
            out[a2] += prior.bit_count()
    return out


def report(records, simulate=False):
    ref = a.ff.to_index([r for r in a.read() if r["batch"] == 0])
    if len(records) != len(ref) or len(records) != 320 or any(set(x) != set(LEVELS) for x in records):
        raise ValueError("Expected one record for each of 320 approaches")
    inputs = {}
    if simulate:
        trials = a.co.read()
        inputs = a.ff.to_index([r for m in a.co.POLICIES for r in a.pt.runs(trials, m)])
    groups = roads.units(a.co.NUSCENES, "log")[0]
    answer = {}
    for level in LEVELS:
        items = [q[level] for q in records]
        index = a.ff.to_index(items)
        if set(index) != set(ref):
            raise ValueError("Repeated or missing approach")
        for k, r in index.items():
            if ("start" in r) != ("start" in ref[k]) or r["report"] != ref[k]["report"]:
                raise ValueError("Changed qualifying stop or first report")
            if level == "reference" and "start" in r:
                for mode in TIMES:
                    if any(r[mode][f] != ref[k][mode][f] for f in ("immediate", "any_contact")):
                        raise ValueError("Failed to recover the original advice timing test")
            if simulate and r != replay(inputs[k], level):
                raise ValueError("Replay mismatch")
        changes = []
        for group in groups:
            c = count([r for r in items if r["street"] in group])
            changes.append(c["at_start"] - c["at_report"])
        overall = count(items)
        answer[level] = dict(
            median=median(level),
            within_two_seconds={v: initial(v, level)[4] for v in (10, 20, 40)},
            overall=overall,
            by_policy={m: count([r for r in items if r["policy"] == m]) for m in a.co.POLICIES},
            group_gains=changes,
        )
    return answer


def read():
    with gzip.open(FILE, "rt") as f:
        return [json.loads(t) for t in f]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--simulate", action="store_true")
    print(json.dumps(report(read(), cli.parse_args().simulate), indent=2, allow_nan=False))
