"""Change only follower advice using the first foggy front-camera frame.

Run python -m fogspeed.camera_advice to summarize or add --simulate for
the driver replays. The policy, camera reports, true driver sight distances
and starting states remain those of the recorded approach. An estimate
at time zero is assumed available immediately.
"""

import argparse
import gzip
import json
import numpy as np

from . import advice_offset as a, timing_curve as curve, visibility_images as images

FILE = a.cohort.RESULTS / "camera_advice.jsonl.gz"
SCENARIOS = ("linear", "linear_skip", "matched", "matched_skip")
CONTROLS = ("truth", "wait")
FIELDS = (*SCENARIOS, *CONTROLS)


def advice(frame, scenario):
    if scenario not in SCENARIOS:
        raise ValueError("Unknown use of the first image")
    if frame["frame"] != 0:
        raise ValueError("Expected the initial view")
    estimate, _ = images.estimate(frame, scenario.split("_")[0])
    if estimate is None:
        if scenario.endswith("_skip"):
            return None
        return a.budget.limit(20.0, 10)
    return a.budget.limit(estimate, 10)


def inventory():
    frames = images.read()
    images.validate(frames)
    start = {images.case(q): q for q in frames if q["frame"] == 0}
    offsets = a.read()
    curve.match(offsets)
    known = {curve.case(r): r for r in offsets}
    return [(r, controls, start[images.case(r)], known[curve.case(r)]) for r, controls in a.inventory()]


def replay(r, frame):
    if images.case(r) != images.case(frame) or frame["frame"] != 0:
        raise ValueError("Unmatched starting frame")
    out = {k: r[k] for k in a.META}
    if not a.cohort.accepted(r):
        return out
    fp, law, x, u = a.population(int(r["fog"][-2:]))
    track = a.early_estimate.bias.path(r)
    lookup = {}
    for name in SCENARIOS:
        speed = advice(frame, name)
        if speed not in lookup:
            cap = fp["v0"] if speed is None else np.minimum(fp["v0"], speed)
            hit, near, path = a.alert.integrate(track, fp, law, x, u, cap, 0, history=True)
            if len(path) != 2400:
                raise ValueError("Missing traffic history")
            meters = float((path[159][0] - x).mean())
            lookup[speed] = [a.encode(hit), a.encode(near), meters]
            del path
        out[name] = lookup[speed]
    return out


def validate(q, r, ref, frame, known):
    live = a.cohort.accepted(r)
    if curve.case(q) != curve.case(r) or images.case(frame) != images.case(r):
        raise ValueError("Incorrect initial frame")
    if set(q) != set(a.META).union(SCENARIOS if live else ()):
        raise ValueError("Invalid treatment or approach")
    if not live:
        return
    check = {
        None: [ref["none"]["any_contact"], ref["none"]["immediate"]],
        a.cap(int(r["fog"][-2:]), "ten"): known["ten"]["0"],
    }
    for opt in SCENARIOS:
        speed = advice(frame, opt)
        hit, conflict, meters = q[opt]
        a.decode(hit)
        a.decode(conflict)
        if not 0.0 <= meters <= 80.000001:
            raise ValueError("Travel outside expected range")
        prev = check.setdefault(speed, q[opt])
        if prev[:2] != q[opt][:2] or (len(prev) == 3 and abs(prev[2] - meters) > 1.0e-8):
            raise ValueError("Identical speed limits give different results")


def read():
    with gzip.open(FILE, "rt") as stream:
        return [json.loads(r) for r in stream]


def summary(rows, flags, travel, missing, ids, intervals):
    selected = [rows[i] for i in ids]
    live = sum("linear" in row for row in selected)
    subset = flags[ids]
    info = dict(
        pairs=len(ids) * a.N,
        replays=live * a.N,
        missing=missing[ids].sum(axis=0).tolist(),
        missing_stops=missing[[i for i in ids if "linear" in rows[i]]].sum(axis=0).tolist(),
    )
    if intervals:
        samples, omit = curve.resample(selected, subset)
    for j, key in enumerate(FIELDS):
        values = subset[:, j]
        distance = float(travel[ids, j].sum() / live) if live else None
        entry = dict(
            success=int(values.sum()),
            contact=int(live * a.N - values.sum()),
            rate=float(values.mean() * 100.0),
            meters=distance,
        )
        for ctrl in CONTROLS:
            base = FIELDS.index(ctrl)
            delta = curve.paired(values, subset[:, base])
            delta["difference"] = (delta["win"] - delta["loss"]) * 100.0 / info["pairs"]
            if intervals:
                delta["ci"] = curve.series(samples[:, j] - samples[:, base])
                delta["omit"] = (omit[:, j] - omit[:, base]).tolist()
            entry["vs_" + ctrl] = delta
        if intervals:
            entry["ci"] = curve.series(samples[:, j])
        info[key] = entry
    return info


def report(rows, simulate=False):
    sources = {curve.case(r): (r, ref, frame, known) for r, ref, frame, known in inventory()}
    if len(rows) != len(sources) or set(map(curve.case, rows)) != set(sources):
        raise ValueError("Incomplete or repeated approach")
    flags = np.zeros((len(rows), len(FIELDS), a.N), dtype=bool)
    travel = np.zeros(flags.shape[:-1])
    missing = np.zeros((len(rows), len(images.MODES)), dtype=bool)
    for i, q in enumerate(rows):
        r, ref, frame, known = sources[curve.case(q)]
        validate(q, r, ref, frame, known)
        missing[i] = [images.estimate(frame, mode)[0] is None for mode in images.MODES]
        if "linear" not in q:
            continue
        if simulate:
            check = replay(r, frame)
            for opt in SCENARIOS:
                actual = check[opt]
                if actual[:2] != q[opt][:2] or abs(actual[2] - q[opt][2]) > 1.0e-8:
                    raise ValueError("Replay and saved results disagree")
        ten = known["ten"]
        baseline = dict(truth=ten["0"], wait=ten[str(2 * q["report"])])
        for j, label in enumerate(FIELDS):
            hit, _, travel[i, j] = baseline[label] if label in CONTROLS else q[label]
            flags[i, j] = ~a.decode(hit)
    return {
        name: summary(rows, flags, travel, missing, ids, name in ("main", "calibrated"))
        for name, ids in curve.sections(rows)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true")
    print(json.dumps(report(read(), parser.parse_args().simulate), allow_nan=False, indent=2))
