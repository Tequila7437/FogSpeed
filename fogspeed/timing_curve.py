"""Compare the two advice rules at each time relative to image capture.

Run python -m fogspeed.timing_curve for the paired counts and pointwise
intervals. Add --simulate to repeat every rollout. The time grid is common
to both rules. Different negative offsets can map to the same start tick.
"""

import argparse
from functools import lru_cache
import json
import numpy as np
from . import advice_offset as a, advice_deadline as history

RULES = a.RULES
TIMES = np.array(a.OFFSETS)
N = a.N
SEED = a.SEED
DRAWS = 10000
INDEX = {int(t): i for i, t in enumerate(TIMES)}


def case(row):
    return tuple(row[k] for k in a.META)


def match(rows, simulate=False):
    keys = {case(r): (r, ctrl) for r, ctrl in a.inventory()}
    events = {case(q): q for q in history.read() if q["batch"] == 0}
    if set(keys) != set(events) or len(rows) != len(keys) or set(map(case, rows)) != set(keys):
        raise ValueError("Missing or repeated approaches")
    for q in rows:
        r, ctrl = keys[case(q)]
        a.validate(q, r, ctrl)
        if simulate:
            check = a.replay(r)
            for rule in RULES:
                for k, (hit, near, dist) in check.get(rule, {}).items():
                    cell = q[rule][k]
                    if cell[:2] != [hit, near] or abs(cell[2] - dist) > 1.0e-8:
                        raise ValueError("Replay differs from saved results")
    return events


def matrices(rows, events):
    """Store each paired outcome once. The last axis indexes platoons."""
    shape = (len(rows), len(TIMES))
    onset = np.full(shape, -1, dtype=int)
    frame = np.full(len(rows), -1, dtype=int)
    before = np.zeros(shape, dtype=int)
    ok = np.zeros((len(RULES), *shape, N), dtype=bool)
    near = np.zeros(ok.shape[:-1], dtype=int)
    travel = np.zeros_like(near, dtype=float)
    for i, q in enumerate(rows):
        stamp = events[case(q)]
        if ("start" in stamp) != ("ten" in q):
            raise ValueError("Qualification status changed")
        if "ten" not in q:
            continue
        frame[i] = a.capture.trigger(q["report"], 0)
        onset[i] = np.maximum(0, frame[i] + TIMES)
        first = np.full(N, 2401, dtype=int)
        for j, step in stamp["report_time"]:
            first[j] = step
        bound = first[None, :] <= np.minimum(onset[i], frame[i] + 14)[:, None]
        before[i] = bound.sum(axis=1)
        for ix, rule in enumerate(RULES):
            cells = [q[rule][str(k)] for k in onset[i]]
            ok[ix, i] = np.stack([~a.decode(c[0]) for c in cells])
            near[ix, i] = [a.decode(c[1]).sum() for c in cells]
            travel[ix, i] = [c[2] for c in cells]
            if np.any(ok[ix, i] & bound):
                raise ValueError("An update cannot undo contact at or before activation")
    return dict(ok=ok, near=near, travel=travel, frame=frame, before=before)


def sections(rows):
    main = [i for i, r in enumerate(rows) if r["fog"] != "LF10"]
    calibrated = [i for i, r in enumerate(rows) if r["fog"].startswith("LF")]
    yield "main", main
    yield "calibrated", calibrated
    for label, ids in (("main", main), ("calibrated", calibrated)):
        for m in a.cohort.POLICIES:
            yield label + "_" + m, [i for i in ids if rows[i]["policy"] == m]
    for fog in (*a.cohort.STOP, "LF10"):
        yield fog, [i for i, r in enumerate(rows) if r["fog"] == fog]


def blocks(rows):
    units = a.roads.units(a.cohort.NUSCENES, "log")[0]
    groups = [[i for i, q in enumerate(rows) if q["street"] in names] for names in units]
    if len(groups) != 6 or not all(groups) or sum(map(len, groups)) != len(rows):
        raise ValueError("Expected six road and recording groups")
    return groups


@lru_cache(None)
def weights(draws=DRAWS, seed=SEED):
    rng = np.random.default_rng(seed)
    road = rng.multinomial(6, [1 / 6] * 6, size=draws)
    platoon = rng.multinomial(N, [1 / N] * N, size=draws)
    return road, platoon


def resample(rows, flags, draws=DRAWS):
    """Return rates for each draw and leave-one-group-out rates."""
    groups = blocks(rows)
    table = np.stack([flags[g].sum(axis=0) for g in groups])
    counts = N * np.array(list(map(len, groups)))
    road, platoon = weights(draws)
    sample = np.empty((draws, *table.shape[1:-1]))
    matrix = np.moveaxis(table, -1, 1).reshape(6 * N, -1).astype(float)
    for start in range(0, draws, 512):
        ix = slice(start, start + 512)
        w = (road[ix, :, None] * platoon[ix, None, :]).reshape(-1, 6 * N).astype(float)
        rates = 100.0 * (w @ matrix) / (road[ix] @ counts)[:, None]
        sample[ix] = rates.reshape(sample[ix].shape)
    sums = table.sum(axis=-1)
    den = (counts.sum() - counts).reshape((6,) + (1,) * (sums.ndim - 1))
    deleted = 100.0 * (sums.sum(axis=0) - sums) / den
    return sample, deleted


def paired(first, second):
    """Count wins and losses for first against second on identical pairs."""
    if first.shape != second.shape or first.dtype != bool or second.dtype != bool:
        raise ValueError("Incompatible outcomes")
    return dict(win=int((first & ~second).sum()), loss=int((~first & second).sum()))


def series(values):
    return np.percentile(values, [2.5, 97.5], axis=0).T.tolist()


def summarize(rows, m, ids, intervals, draws):
    keep = m["frame"][ids] >= 0
    qualified = int(keep.sum())
    frame = m["frame"][ids][keep, None]
    pairs = len(ids) * N
    replays = qualified * N
    clipped = np.sum(frame + TIMES < 0, axis=0)
    active = np.sum(frame + TIMES <= 0, axis=0)
    bound = replays - m["before"][ids].sum(axis=0)
    ok = m["ok"][:, ids]
    counts = ok.sum(axis=(1, 3))
    if np.any(counts > bound):
        raise ValueError("Contact bound violated")
    result = dict(
        pairs=pairs,
        replays=replays,
        clipped=clipped.tolist(),
        at_start=active.tolist(),
        upper=[int(b) if d <= 14 else None for d, b in zip(TIMES, bound)],
    )
    travel = m["travel"][:, ids].sum(axis=1)
    near = m["near"][:, ids].sum(axis=1)
    if intervals:
        boot, deleted = resample([rows[i] for i in ids], np.moveaxis(ok, 1, 0), draws)
    for j, name in enumerate(RULES):
        c = counts[j]
        last = int(np.flatnonzero(c >= c[0])[-1]) if qualified else None
        rule = dict(
            success=c.tolist(),
            contact=(replays - c).tolist(),
            conflict=near[j].tolist(),
            rate=(100.0 * c / pairs).tolist(),
            distance=(travel[j] / qualified).tolist() if qualified else None,
            latest=float(TIMES[last] / a.STEP) if qualified else None,
            rises=int(np.sum(np.diff(c) > 0)),
            peak=int(c.max()),
            start_vs_capture=paired(ok[j, :, 0], ok[j, :, INDEX[0]]),
            start_vs_report=paired(ok[j, :, 0], ok[j, :, INDEX[14]]),
        )
        if qualified:
            rule["start_vs_latest"] = paired(ok[j, :, 0], ok[j, :, last])
        if intervals:
            rule["ci"] = series(boot[:, j])
            rule["vs_start"] = series(boot[:, j] - boot[:, j, [0]])
            rule["omit"] = deleted[:, j].T.tolist()
        result[name] = rule
    result["ten_vs_standard"] = dict(
        diff=(100.0 * (counts[0] - counts[1]) / pairs).tolist(),
        win=(ok[0] & ~ok[1]).sum(axis=(0, 2)).tolist(),
        loss=(~ok[0] & ok[1]).sum(axis=(0, 2)).tolist(),
    )
    if intervals:
        result["ten_vs_standard"]["ci"] = series(boot[:, 0] - boot[:, 1])
        result["ten_vs_standard"]["omit"] = (deleted[:, 0] - deleted[:, 1]).T.tolist()
    return result


def report(rows, simulate=False, draws=DRAWS):
    data = matrices(rows, match(rows, simulate))
    results = dict(
        seconds=(TIMES / a.STEP).tolist(),
        draws=draws,
        seed=SEED,
        caps={k: [a.cap(v, k) for v in (10, 20, 40)] for k in RULES},
    )
    for name, ids in sections(rows):
        results[name] = summarize(rows, data, ids, name in ("main", "calibrated"), draws)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--simulate", action="store_true")
    print(json.dumps(report(a.read(), p.parse_args().simulate), allow_nan=False, indent=2))
