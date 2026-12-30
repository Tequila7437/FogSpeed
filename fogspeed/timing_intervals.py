"""Paired intervals for rates with different denominators in the timing tests.

Run python3 -m fogspeed.timing_intervals. Each draw keeps the approaches
on one road or recording together. It also preserves each platoon's identity
across all approaches, fog levels, policies and advice times.
"""

import json
import numpy as np

from . import advice_deadline as events, capture, cohort, roads

SEED = 2026122925
DRAWS = 10000
N = 200


def totals(records):
    """Keep all failed approaches in the success denominator."""
    keys = ("pairs", "stops", "wait", "start", "camera", "report")
    matrix = {k: np.zeros(N, dtype=np.int64) for k in keys}
    matrix["pairs"][:] = len(records)
    for row in records:
        if "start" not in row:
            if "report_time" in row:
                raise ValueError("Failed approach has replay data")
            continue
        matrix["stops"] += 1
        frame = capture.trigger(row["report"], 0)
        report = capture.trigger(row["report"], 7)
        if frame is None or not 0 <= frame < report <= 2400:
            raise ValueError("Missing time for a qualifying stop")
        for name, field in (("wait", "report_time"), ("start", "start")):
            seen = set()
            for i, step in row[field]:
                if i in seen or not 0 <= i < N or not 0 < step <= 2400:
                    raise ValueError("Invalid first contact")
                seen.add(i)
                matrix[name][i] += 1
                if name == "wait":
                    matrix["camera"][i] += int(step <= frame)
                    matrix["report"][i] += int(step <= report)
    return matrix


def metrics(data):
    """Return numerator and denominator in the same units for each statistic."""
    n, r = data["pairs"], data["stops"]
    w, e, c, t = (data[k] for k in ("wait", "start", "camera", "report"))
    return {
        "contact_wait": (w, r),
        "contact_start": (e, r),
        "by_capture_among_contacts": (c, w),
        "by_report_among_contacts": (t, w),
        "by_capture_among_stops": (c, r),
        "by_report_among_stops": (t, r),
        "success_wait": (r - w, n),
        "success_start": (r - e, n),
        "success_bound_at_capture": (r - c, n),
        "success_bound_at_report": (r - t, n),
        "gain_over_capture_bound": (c - e, n),
    }


def group_data(rows):
    blocks = roads.units(cohort.NUSCENES, "log")[0]
    groups = [[r for r in rows if r["street"] in streets] for streets in blocks]
    if len(groups) != 6 or sum(map(len, groups)) != len(rows) or not all(groups):
        raise ValueError("Expected all six groups of roads and recordings")
    matrices = [totals(g) for g in groups]
    return {key: np.stack([table[key] for table in matrices]) for key in matrices[0]}


def ratios(top, bottom):
    x, y = np.broadcast_arrays(top, bottom)
    if np.any(y < 0):
        raise ValueError("Negative denominator")
    values = np.full(x.shape, np.nan)
    np.divide(x * 100.0, y, out=values, where=y > 0)
    return values


def interval(rows, draws=DRAWS):
    table = group_data(rows)
    rng = np.random.default_rng(SEED)
    road = rng.multinomial(6, [1 / 6] * 6, size=draws)
    platoon = rng.multinomial(N, [1 / N] * N, size=draws)
    sample = {k: np.sum((road @ counts) * platoon, axis=1) for k, counts in table.items()}
    omit = {k: counts.sum() - counts.sum(axis=1) for k, counts in table.items()}
    point = {k: int(counts.sum()) for k, counts in table.items()}
    rates = {}
    for k, (num, den) in metrics(point).items():
        if den <= 0:
            raise ValueError("No observations for the pooled rate")
        values = ratios(*metrics(sample)[k])
        present = np.isfinite(values)
        if not present.any():
            raise ValueError("No defined bootstrap estimate")
        deleted = ratios(*metrics(omit)[k])
        rates[k] = dict(
            estimate=100.0 * num / den,
            interval=np.percentile(values[present], [2.5, 97.5]).tolist(),
            undefined=int((~present).sum()),
            omit=[float(p) if np.isfinite(p) else None for p in deleted],
        )
    return dict(counts=point, rates=rates)


def report():
    rows = events.read()
    ref = events.report(rows)
    base = [r for r in rows if r["batch"] == 0]
    parts = {
        "main": [r for r in base if r["fog"] != "LF10"],
        "dense": [r for r in base if r["fog"] == "LF10"],
        "calibrated": [r for r in base if r["fog"].startswith("LF")],
    }
    out = {}
    for label, n in (("main", 80), ("dense", 20), ("calibrated", 60)):
        cases = parts[label]
        unique = {(r["policy"], r["street"], r["fog"], r["seed"]) for r in cases}
        groups = {m: [r for r in cases if r["policy"] == m] for m in cohort.POLICIES}
        if len(unique) != n * 4 or any(len(g) != n for g in groups.values()):
            raise ValueError("Missing, duplicate or unevenly sampled approaches")
        result = interval(cases)
        result["models"] = {m: {k: int(v.sum()) for k, v in totals(g).items()} for m, g in groups.items()}
        out[label] = result
        if label != "calibrated":
            original = ref["main" if label == "main" else "calibrated"]
            if (
                result["rates"]["gain_over_capture_bound"]["interval"]
                != original["comparison"]["interval"]
            ):
                raise ValueError("Interval for the timing contrast has changed")
    out["extra"] = {}
    for j in range(1, 5):
        cases = [r for r in rows if r["batch"] == j]
        if len(cases) != 320:
            raise ValueError("Incomplete additional platoon sample")
        counts = {k: int(v.sum()) for k, v in totals(cases).items()}
        if counts["wait"] <= 0 or counts["stops"] != out["main"]["counts"]["stops"]:
            raise ValueError("Inconsistent replays")
        out["extra"][str(j)] = counts
    return out


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
