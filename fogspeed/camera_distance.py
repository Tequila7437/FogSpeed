"""Compare the camera reading with fixed limits at matched travel.

Run python -m fogspeed.camera_distance to summarize the 400 approaches.
Add --simulate to regenerate the missing fixed limits in calibrated fog
at 10 m and both speed rules with the same initial camera estimate.
"""

import argparse
import gzip
import json
import numpy as np

from . import camera_advice as ca, fixed_comparison as mix, limits
from . import timing_curve as curve

FILE = ca.a.cohort.RESULTS / "camera_distance.jsonl.gz"
ID = ca.images.case
NAMES = ("image", "standard_image", "same_fallback", "standard_truth")


def caps(fp, truth, frame):
    estimate = frame["lin"][0]
    value = 20.0 if estimate is None else estimate
    rule = ca.a.budget.simulator().C.v_safe_human
    speed = rule(value)
    target = ca.a.budget.limit(value, 10)
    if frame["frame"] != 0 or target != ca.advice(frame, "linear"):
        raise ValueError("Different input estimate")
    values = (target, speed, target if estimate is None else speed, rule(truth))
    return {key: np.minimum(fp["v0"], limit) for key, limit in zip(NAMES, values)}


def simulate(r, frame):
    result = {key: r[key] for key in ca.a.META}
    if not ca.a.cohort.accepted(r):
        return result
    vis = int(r["fog"][-2:])
    fp, law, x, u = ca.a.population(vis)
    path = ca.a.early_estimate.bias.path(r)
    options = caps(fp, vis, frame)
    if r["fog"] == "LF10":
        for key in mix.OPTIONS:
            options[key] = limits.speeds(fp, vis, key)["v0"]
    saved = {}
    for key, target in options.items():
        cache = target.tobytes()
        if cache not in saved:
            hit, near, history = ca.a.alert.integrate(path, fp, law, x, u, target, 0, history=True)
            meters = (history[159][0] - x).mean(axis=1)
            saved[cache] = dict(
                strike=ca.a.encode(hit), conflict=ca.a.encode(near), meters=meters.tolist()
            )
            del history
        result[key] = saved[cache]
    return result


def read():
    with gzip.open(FILE, "rt") as src:
        return [json.loads(line) for line in src]


def records(rows, replay=False):
    controls = {ID(q): q for q in limits.read() if q["law"] == "standard"}
    images = {ID(q): q for q in ca.read()}
    sources = {ID(r): (r, frame, old) for r, _, frame, old in ca.inventory()}
    if len(rows) != len(sources) or set(map(ID, rows)) != set(sources):
        raise ValueError("Incorrect approaches")
    comparisons = []
    for q in rows:
        k = ID(q)
        r, frame, old = sources[k]
        keep = ca.a.cohort.accepted(r)
        fields = set(ca.a.META)
        if keep:
            fields.update(NAMES)
            if q["fog"] == "LF10":
                fields.update(mix.OPTIONS)
        if set(q) != fields or curve.case(q) != curve.case(r):
            raise ValueError("Incomplete controls")
        base = {key: r[key] for key in ca.a.META}
        if keep:
            for tag, old_item in (
                ("image", images[k]["linear"]),
                ("standard_truth", old["standard"]["0"]),
            ):
                item = q[tag]
                if [item["strike"], item["conflict"]] != old_item[:2] or abs(
                    np.mean(item["meters"]) - old_item[2]
                ) > 1.0e-8:
                    raise ValueError("Recorded outcomes disagree")
            if frame["lin"][0] is not None:
                limits.compare(q["standard_image"], q["same_fallback"])
            else:
                limits.compare(q["image"], q["same_fallback"])
            if replay:
                replicate = simulate(r, frame)
                for name in fields - set(ca.a.META):
                    limits.compare(q[name], replicate[name])
            options = q if q["fog"] == "LF10" else controls[k]
            for name in mix.OPTIONS:
                base[name] = options[name]
            # The last entry in the existing optimizer is the adaptive arm.
            base["ten"] = q["image"]
        comparisons.append(base)
    return comparisons


def report(rows, replay=False, draws=10000):
    matched = records(rows, replay)
    result = {}
    for name, indices in curve.sections(rows):
        if name not in ("main", "calibrated"):
            continue
        data = [matched[i] for i in indices]
        stats = mix.compare(data, draws)
        stats["estimates"]["image"] = stats["estimates"].pop("ten")
        stops = stats["replays"] // 200
        flags = np.zeros((len(data), len(NAMES), 200), bool)
        total = np.zeros(len(NAMES))
        for j, index in enumerate(indices):
            row = rows[index]
            if "image" in row:
                for n, key in enumerate(NAMES):
                    d, ok, _ = limits.values(row[key])
                    flags[j, n] = ok
                    total[n] += d.mean()
        boot, _ = curve.resample(data, flags, draws)
        paired = {}
        for j, key in enumerate(NAMES):
            r = curve.paired(flags[:, 0], flags[:, j])
            r["successes"] = int(flags[:, j].sum())
            r["meters"] = float(total[j] / stops)
            r["benefit"] = (r["win"] - r["loss"]) * 100.0 / stats["pairs"]
            r["interval"] = curve.series(boot[:, 0] - boot[:, j])
            paired[key] = r
        if paired["image"]["successes"] != stats["estimates"]["image"]["successes"]:
            raise ValueError("Policy counts changed during resampling")
        stats["rules"] = paired
        result[name] = stats
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true")
    print(json.dumps(report(read(), parser.parse_args().simulate), allow_nan=False, indent=2))
