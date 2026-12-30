"""Pair two fog renderings on the same approach and align the camera clocks.

Run python3 -m fogspeed.capture_pairs. The recorded approach of each vehicle
is unchanged. The shared observation window ends at the earlier capture time.
"""

from itertools import product
import json
from statistics import median

from . import advice_deadline as timing

MODES = ("shared", "extra", "capture", "report", "end")
N = timing.N


def before(row, shared):
    image = timing.capture.trigger(row["report"], 0)
    if shared > image:
        raise ValueError("The common interval ends after image capture")
    times = dict(row["report_time"])
    if len(times) != len(row["report_time"]) or any(
        type(k) is not int or not 0 <= k < N or type(t) is not int or not 1 <= t <= 2400
        for k, t in times.items()
    ):
        raise ValueError("Invalid first contact")

    def events(t):
        return {i for i, tick in times.items() if tick <= t}

    first = events(shared)
    captured = events(image)
    return dict(
        shared=first, extra=captured - first, capture=captured, report=events(image + 14), end=set(times)
    )


def tally(items):
    flags = [[int("report_time" in q) for q in pair] for pair in items]
    pairs = [r for r, (a, b) in zip(items, flags) if a and b]
    valid = [r for r in pairs if all(t["report"] is not None for t in r)]
    out = dict(
        approaches=len(items),
        qualifying=[sum(k) for k in zip(*flags)],
        both=len(pairs),
        matched=len(valid),
        replays=N * len(valid),
    )
    if not valid:
        return out
    counts = {name: [0] * 4 for name in MODES}
    shifts = []
    for left, right in valid:
        a, b = [timing.capture.trigger(r["report"], 0) for r in (left, right)]
        shifts.append(b - a)
        x, y = [before(q, min(a, b)) for q in (left, right)]
        for m in MODES:
            for j, subset in enumerate([x[m], y[m], y[m] - x[m], x[m] - y[m]]):
                counts[m][j] += len(subset)
    for name, (a, b, c, d) in counts.items():
        if b - a != c - d or a + c > N * len(valid):
            raise ValueError("Unpaired event counts")
        out[name] = dict(conventional=a, calibrated=b, new=c, removed=d)
    if any(counts["capture"][i] != counts["shared"][i] + counts["extra"][i] for i in (0, 1)):
        raise ValueError("The time windows do not partition all contacts")
    out["capture_time"] = dict(
        earlier=sum(d < 0 for d in shifts),
        same=shifts.count(0),
        later=sum(d > 0 for d in shifts),
        median_change_s=median(shifts) / timing.CLOCK,
    )
    return out


def report(data):
    refs = {timing.identifier(q): q for _, q in timing.inventory() if q["batch"] == 0}
    selected = [r for r in data if r["batch"] == 0]
    if len(selected) != 400 or set(map(timing.identifier, selected)) != set(refs) or len(refs) != 400:
        raise ValueError("Incomplete or duplicated approaches")
    index = {}
    for q in selected:
        timing.check(q, refs[timing.identifier(q)])
        key = (q["policy"], q["street"], q["seed"], q["fog"])
        if key in index:
            raise ValueError("Repeated approach")
        index[key] = q
    models = timing.a.co.POLICIES
    streets = timing.a.co.NUSCENES
    if set(index) != set(product(models, streets, "HJ", ("S10", "LF10", "S20", "LF20", "LF40"))):
        raise ValueError("Unmatched road, policy, seed or fog")
    results = {}
    for v in ("10", "20"):
        pairs = [(index[(*k, "S" + v)], index[(*k, "LF" + v)]) for k in product(models, streets, "HJ")]
        rec = {"all": tally(pairs)}
        for label, keys in [("policy", models), ("street", streets)]:
            rec[label] = {k: tally([z for z in pairs if z[0][label] == k]) for k in keys}
        results[v] = rec
    return results


if __name__ == "__main__":
    print(json.dumps(report(timing.read()), indent=2, allow_nan=False))
