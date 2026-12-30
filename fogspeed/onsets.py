"""Compare timing, contact, immediate conflicts and distance for the same followers.

Run python3 -m fogspeed.onsets to read the recorded trials. Add --simulate to
replay the five advice times in 0.05 s steps over each 120 s approach.
"""

import argparse
import gzip
import json
from itertools import product

import numpy as np

from . import alert, early_estimate as estimates

co = estimates.cohort
FILE = co.RESULTS / "onsets.jsonl.gz"
LAGS = ("start", "1s", "2s", "3s", "report_time")
DESIGN = tuple((name, 0) for name in estimates.GROUPS) + tuple(
    ("realtime", batch) for batch in alert.pt.BATCHES if batch
)
MARKERS = ("hit", "first")
WINDOWS = (4, 8)
KEYS = {"group", "batch", *estimates.FIELDS}


def initial(group, batch, visibility):
    if (group, batch) not in DESIGN:
        raise ValueError("Unscheduled group")
    if group == "transfer":
        return estimates.budget.population("PandaSet", visibility)
    return alert.pt.population(batch, visibility)


def replay(group, batch, r):
    data = {name: r[name] for name in estimates.FIELDS}
    data.update(group=group, batch=batch)
    if not co.accepted(r):
        return data
    report = r["report"]
    if report is not None and not 0 <= report < len(r["v"]):
        raise ValueError("Report outside the trajectory")
    v = int(r["fog"][-2:])
    fp, law, x, u = initial(group, batch, v)
    if x.shape != (200, 10) or u.shape != x.shape:
        raise ValueError("Invalid platoons")
    target = np.minimum(fp["v0"], estimates.budget.limit(v, 10))
    track = estimates.bias.path(r)
    for mode in LAGS:
        step = alert.step(mode, report)
        contact, conflict, path = alert.integrate(track, fp, law, x, u, target, step, history=True)
        if len(path) != 2400:
            raise ValueError("Incomplete replay")
        cell = {"hit": estimates.encode(contact), "first": estimates.encode(conflict)}
        for seconds in WINDOWS:
            distance = path[seconds * 20 - 1][0] - x
            cell[str(seconds)] = float(distance.mean())
        data[mode] = cell
        del path
    return data


def archive():
    early = {(r["group"], estimates.case(r)): r for r in estimates.read()}
    timing = {(r["batch"], estimates.case(r)): r for r in alert.read()}
    if len(early) != 940 or len(timing) != 1600:
        raise ValueError("Incomplete archived trials")
    return early, timing


def compare(row, run, archives):
    group, batch = row["group"], row["batch"]
    if (group, batch) not in DESIGN or estimates.case(row) != estimates.case(run):
        raise ValueError("Unmatched trajectory")
    tables = []
    if not batch:
        tables.append(
            (
                archives[0][group, estimates.case(row)],
                ("hit", "first"),
                {"start": "start", "report_time": "wait"},
            )
        )
    if group == "realtime":
        known = ("start", "report_time") if batch else LAGS
        tables.append(
            (archives[1][batch, estimates.case(row)], ("any_contact", "immediate"), {m: m for m in known})
        )
    accepted = co.accepted(run)
    if set(row) != KEYS.union(LAGS if accepted else ()):
        raise ValueError("Missing or extra advice timing")
    if any(("start" in ref) != accepted for ref, _, __ in tables):
        raise ValueError("Inconsistent stopping status")
    if not accepted:
        return
    for mode in LAGS:
        cell = row[mode]
        if set(cell) != {"hit", "first", "4", "8"} or not 0 <= cell["4"] <= cell["8"] <= 80.000001:
            raise ValueError("Invalid travel distance")
        for key in MARKERS:
            estimates.decode(cell[key])
        for ref, labels, choices in tables:
            if mode not in choices:
                continue
            baseline = ref[choices[mode]]
            if any(cell[a] != baseline[b] for a, b in zip(MARKERS, labels)):
                raise ValueError("Different contact or conflict")
            if "meters" in baseline and abs(cell["8"] - baseline["meters"]) > 1.0e-8:
                raise ValueError("Different travel with reference advice")


def count(rows):
    eligible = [r for r in rows if "start" in r]
    pairs = 200 * len(rows)
    stats = {
        "approaches": len(rows),
        "stops": len(eligible),
        "pairs": pairs,
        "replays": 200 * len(eligible),
    }
    for mode in LAGS:
        cell = {}
        for key, event in zip(MARKERS, ("platoon", "joint")):
            gains = losses = successful = 0
            for r in eligible:
                zero, current = (int(r[m][key], 16) for m in ("start", mode))
                successful += 200 - current.bit_count()
                gains += (zero & ~current).bit_count()
                losses += (~zero & current).bit_count()
            cell[event] = {"successes": successful, "gain": gains, "loss": losses}
        for name in ("4", "8"):
            cell[name] = float(np.mean([q[mode][name] for q in eligible])) if eligible else None
        stats[mode] = cell
    return stats


def read():
    with gzip.open(FILE, "rt") as f:
        return [json.loads(line) for line in f]


def report(rows, simulate=False):
    drives, extra = co.read(), estimates.dense.read()
    refs = archive()
    if len(rows) != sum(4 * estimates.GROUPS[g] for g, _ in DESIGN):
        raise ValueError("Incorrect row count")
    stats = {}
    for group, batch in DESIGN:
        block = [r for r in rows if (r["group"], r["batch"]) == (group, batch)]
        runs = {
            estimates.case(r): r
            for policy in co.POLICIES
            for r in estimates.trials(group, drives, policy, extra)
        }
        if set(runs) != set(map(estimates.case, block)) or len(block) != len(runs):
            raise ValueError("Unpaired design")
        for row in block:
            run = runs[estimates.case(row)]
            compare(row, run, refs)
            if simulate:
                trial = replay(group, batch, run)
                if set(trial) != set(row):
                    raise ValueError("Inconsistent qualification")
                for mode in LAGS if "start" in row else ():
                    a, b = trial[mode], row[mode]
                    if any(a[k] != b[k] for k in MARKERS) or any(
                        abs(a[k] - b[k]) > 1.0e-8 for k in ("4", "8")
                    ):
                        raise ValueError("Simulation disagrees with archive")
        result = {p: count([r for r in block if r["policy"] == p]) for p in co.POLICIES}
        result["all"] = count(block)
        stats[f"{group}_{batch}"] = result
    return stats


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--simulate", action="store_true")
    print(json.dumps(report(read(), args.parse_args().simulate), indent=2, allow_nan=False))
