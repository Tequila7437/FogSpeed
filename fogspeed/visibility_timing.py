"""Cross the availability of visibility for the automated vehicle and its followers.

Run python -m fogspeed.visibility_timing to recompute the paired effects.
Add --simulate to repeat the ten-driver simulations for the recorded approaches.
"""

import argparse
import gzip
from itertools import product
import json

import numpy as np

from . import alert, matched, shared_visibility as sv

co, ff, bt, b = sv.co, sv.ff, sv.bt, sv.b
RESULT = co.RESULTS / "visibility_timing.jsonl.gz"
ARMS = ("g8", "late1", "late2", "late3")
DELAYS = ("start", "1s", "2s", "3s")
FIELDS = ("contact_free", "joint")


def select(records, model):
    return [r for r in ff.select(records, model, "approach") if r["arm"] in ARMS]


def settings(row):
    """Keep the car-following state at the end of the 100-second warm-up."""
    visibility = int(row["fog"].strip("SLF"))
    fp, law, x, u = b.population("nuScenes", visibility)
    limit = b.ad.desired(fp, b.limit(visibility, 10))["v0"]
    return sv.path(row), fp, law, x, u, limit


def replay(row, delays=DELAYS):
    """The recorded leader receives visibility at the time indicated by arm."""
    if row["kind"] != "st" or row["arm"] not in ARMS or not set(delays) <= set(DELAYS):
        raise ValueError("Expected a recorded approach and valid advice times")
    item = {k: row[k] for k in ff.FIELDS}
    if b.accepted(row):
        initial = settings(row)
        for delay in delays:
            touch, danger, _ = alert.integrate(*initial, alert.step(delay, None))
            item[delay] = {"contact_free": bt.encode(~touch), "joint": bt.encode(~danger)}
    return item


def check(records, data, models=co.POLICIES):
    expected = ff.to_index(r for m in models for r in select(records, m))
    observed = ff.to_index(r for r in data if r["policy"] in models)
    if set(expected) != set(observed) or len(observed) != 320 * len(models):
        raise ValueError("Incomplete timing experiment")
    for key, r in observed.items():
        fields = set(ff.FIELDS)
        if b.accepted(expected[key]):
            fields.update(DELAYS)
        if set(r) != fields:
            raise ValueError("Timing profiles disagree with the recorded stopping outcome")
        for mode in set(DELAYS) & fields:
            if set(r[mode]) != set(FIELDS):
                raise ValueError("Missing traffic outcome")
            for k in FIELDS:
                bt.decode(r[mode][k])
    return observed


def permute(changes):
    """Change the sign of each independent road and recording group together."""
    if not changes:
        raise ValueError("Empty contrast")
    return sum(abs(sum(x)) >= abs(sum(changes)) for x in product(*[(v, -v) for v in changes])) / (
        2 ** len(changes)
    )


def compare(n, y, draws):
    """Effect of two seconds of delay, with the immediate case as the reference."""
    a, c, d, e = y[0, 0], y[2, 0], y[0, 2], y[2, 2]
    names = ("both", "vehicle", "drivers", "drivers_after_vehicle", "interaction")
    contrasts = ((a, e), (a, c), (a, d), (c, e), (d - a, e - c))
    out = {name: bt.effect(n, x, z, draws) for name, (x, z) in zip(names, contrasts)}
    out["both"]["p"] = permute(out["both"]["changes"])
    total = out["vehicle"]["change"] + out["drivers"]["change"] + out["interaction"]["change"]
    if not np.isclose(total, out["both"]["change"]):
        raise ArithmeticError("Timing effects do not add up")
    return out


def tabulate(index, models, draws):
    """Rows index vehicle delay. Columns index the time of advice to followers."""
    n = np.zeros(len(co.NUSCENES), int)
    y = np.zeros((2, 4, 4, len(n), 200), int)
    pairs = np.zeros((2, 2), int)
    stops = np.zeros(4, int)
    delta = np.zeros((2, 2, 2), int)
    for m, street, fog, seed in product(models, co.NUSCENES, co.STOP, "HJ"):
        i = co.NUSCENES.index(street)
        n[i] += 1
        runs = [index[m, "st", street, fog, seed, arm] for arm in ARMS]
        keep = [int("start" in r) for r in runs]
        stops += keep
        pair = keep[0], keep[2]
        pairs[pair] += 1
        for j, r in enumerate(runs):
            if not keep[j]:
                continue
            for k, mode in enumerate(DELAYS):
                for f, field in enumerate(FIELDS):
                    score = bt.decode(r[mode][field])
                    y[f, j, k, i] += score
                    if (j, k) in ((0, 0), (2, 2)):
                        delta[(f,) + pair] += (1 if j else -1) * int(score.sum())
    result = dict(stops=stops.tolist(), paired=pairs.tolist(), approaches=int(n.sum()))
    for k, field in enumerate(FIELDS):
        matrix = y[k].sum(axis=(-2, -1))
        if delta[k].sum() != matrix[2, 2] - matrix[0, 0]:
            raise ArithmeticError("Transition counts disagree with the total")
        result[field] = dict(
            counts=matrix.tolist(), changes=delta[k].tolist(), effects=compare(n, y[k], draws)
        )
    return result


def report(records, data, draws=10000):
    index = check(records, data)
    result = {m: tabulate(index, [m], draws) for m in co.POLICIES}
    adjusted = matched.holm({m: v["contact_free"]["effects"]["both"]["p"] for m, v in result.items()})
    for m, p in adjusted.items():
        result[m]["contact_free"]["effects"]["both"]["adjusted"] = p
    result["all"] = tabulate(index, co.POLICIES, draws)
    return result


def read():
    with gzip.open(RESULT, "rt", encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    rows, saved = co.read(), read()
    if args.simulate:
        if ff.to_index(replay(r) for policy in co.POLICIES for r in select(rows, policy)) != ff.to_index(
            saved
        ):
            raise ArithmeticError("Traffic outcomes changed")
    print(json.dumps(report(rows, saved), indent=2))
