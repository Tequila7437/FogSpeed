"""Locate the first contact in a platoon, before any simulated post-impact motion.

Run python -m fogspeed.queue to read the counts. Add --simulate to recover
vehicle positions and speeds from the driving and car-following models.
"""

import argparse
import gzip
import json
import numpy as np
from . import travel as tv
from . import following as ff, cohort as co

FILE = co.RESULTS / "queue.jsonl.gz"
AFTER = (0, 5, 10, 20, 30, 60)
COUNT = 10


def classify(contacts, prior):
    """Identify the following vehicle by position. Use 11 for ties."""
    if contacts.shape != (COUNT,) or not np.any(contacts) or prior.shape != (COUNT,):
        raise ValueError("Missing first impact or speeds")
    drivers = np.flatnonzero(contacts)
    if len(drivers) > 1:
        return COUNT + 1, None
    pos = int(drivers[0])
    if not np.isfinite(prior[pos]):
        raise ValueError("Missing speed before impact")
    return pos + 1, int(prior[pos] < 0.5)


def identify(ticks, track, data, u):
    events = []
    when = data["t_crash"]
    for j, tick in enumerate(ticks):
        if tick < 0:
            if np.any(np.isfinite(when[j])):
                raise ValueError("Unexpected contact")
            continue
        if int(round(np.nanmin(when[j]) * 20)) != tick:
            raise ValueError("Contact occurred at a different time")
        t = track[0][tick]
        prior = u[j] if tick == 1 else data["traj"][tick - 2][2][j]
        preceding = np.r_[track[1][tick - 1], prior[:-1]]
        hits = np.abs(when[j] - t) < 1e-9
        i, stationary = classify(hits, preceding)
        events.append([j, i, stationary])
    return events


def trace(r, item):
    summary = {k: r[k] for k in ff.FIELDS}
    if not tv.ba.b.accepted(r):
        return summary
    sim = tv.ba.b.simulator()
    v = int(r["fog"].strip("SLF"))
    path = tv.sv.path(r)
    fp, law, x, u = tv.ba.b.population("nuScenes", v)
    for rule in tv.RULES:
        p = tv.ba.parameters(fp, v, rule)
        state = sim.D.simulate(
            path, p, idm=law, x_init=x.copy(), v_init=u.copy(), keep_traj=200, model="idm"
        )
        summary[rule] = identify(item[rule]["first"], path, state, u)
        del state
    return summary


def replay(records, trips, m):
    d = ff.to_index(trips)
    for r in tv.select(records, m):
        yield trace(r, d[tuple(r[k] for k in ff.FIELDS)])


def describe(rows, trips, models):
    ref = ff.to_index(r for r in trips if r["policy"] in models)
    items = ff.to_index(r for r in rows if r["policy"] in models)
    if set(items) != set(ref) or len(ref) != 80 * len(models):
        raise ValueError("Incomplete driving records")
    summary = {}
    for rule in tv.RULES:
        cells = {
            k: np.zeros(COUNT + 1, int)
            for k in ("during", "after", "stationary_during", "stationary_after")
        }
        qualified = 0
        clear = np.zeros(len(AFTER) + 1, int)
        for key, row in items.items():
            old = ref[key]
            if (rule in row) != (rule in old):
                raise ValueError("Different samples in the two analyses")
            if rule not in old:
                continue
            qualified += 1
            times = np.asarray(old[rule]["first"])
            if [p[0] for p in row[rule]] != np.flatnonzero(times >= 0).tolist():
                raise ValueError("Inconsistent first contacts")
            for platoon, idx, stopped in row[rule]:
                if (
                    not 1 <= idx <= COUNT + 1
                    or (idx == COUNT + 1 and stopped is not None)
                    or (idx != COUNT + 1 and stopped not in (0, 1))
                ):
                    raise ValueError("Invalid vehicle index or speed class")
                stage = "after" if times[platoon] > old["last"] else "during"
                cells[stage][idx - 1] += 1
                if stopped:
                    cells["stationary_" + stage][idx - 1] += 1
            for j, tick in enumerate([old["last"] + 20 * w for w in AFTER] + [2400]):
                clear[j] += np.sum((times < 0) | (times > tick))
        if (
            clear[0] + cells["during"].sum() != qualified * 200
            or clear[-1] + cells["after"].sum() != clear[0]
            or np.any(np.diff(clear) > 0)
        ):
            raise ArithmeticError("Non-monotone or inconsistent event series")
        summary[rule] = dict(
            qualifying=qualified,
            all=len(items) * 200,
            clear=clear.tolist(),
            **{k: v.tolist() for k, v in cells.items()},
        )
    return summary


def read():
    with gzip.open(FILE, "rt", encoding="utf8") as stream:
        return [json.loads(x) for x in stream]


def report(rows, trips):
    return {
        k: describe(rows, trips, models)
        for k, models in [("all", co.POLICIES)] + [(m, [m]) for m in co.POLICIES]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true")
    options = parser.parse_args()
    trips = tv.read()
    items = read()
    if options.simulate:
        data = co.read()
        again = ff.to_index(row for m in co.POLICIES for row in replay(data, trips, m))
        if again != ff.to_index(items):
            raise ArithmeticError("Contact positions do not match")
    print(json.dumps(report(items, trips), indent=2))
