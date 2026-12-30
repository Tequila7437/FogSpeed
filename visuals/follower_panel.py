"""Prepare 10 paired position counts under each rear-perception condition."""

from collections import defaultdict
from itertools import product
from math import isfinite
from statistics import median

from fogspeed import cohort as co, exposure, following
from visuals.traffic_panel import NAMES


def difference_trace(pairs, seconds):
    """Median of paired speed differences at 10 Hz, up to receipt."""
    stop = 10 * seconds
    eligible = []
    for early, late in pairs:
        if min(len(early), len(late)) <= stop:
            continue
        delta = [late[i] - early[i] for i in range(stop + 1)]
        if not all(isfinite(v) for v in delta):
            raise ValueError("Speed is missing before receipt")
        eligible.append(delta)
    if not eligible:
        return None
    return {
        "n": len(eligible),
        "v": [round(median(point), 6) for point in zip(*eligible, strict=True)],
        "higher": sum(row[-1] > 0 for row in eligible),
        "lower": sum(row[-1] < 0 for row in eligible),
    }


def panel(positions=None, tests=None, models=co.POLICIES, traces=None):
    if traces is None and positions is None:
        traces = co.read()
    if positions is None:
        positions = following.read()
    if tests is None:
        tests = exposure.read()
    out = {}
    for m in models:
        ref = [x for x in positions if x["policy"] == m and x["kind"] == "st"]
        extra = [x for x in tests if x["policy"] == m]
        by_run = following.to_index(ref)
        compare = following.to_index(extra)
        if len(ref) != 400 or len(extra) != 240:
            raise ValueError("Incomplete follower tests")
        groups = defaultdict(dict)
        for key, r in by_run.items():
            match = (r["street"], r["fog"], r["seed"])
            observation = r["stop"]
            modes = {"baseline": observation}
            if r["arm"] in exposure.ARMS:
                if compare[key]["baseline"] != observation:
                    raise ValueError("Baseline counts differ")
                modes = {k: compare[key][k] for k in exposure.MODES}
            if any((v is None) != (observation is None) for v in modes.values()):
                raise ValueError("Follower perception cannot change the recorded drive")
            groups[match][r["arm"]] = modes
        if set(groups) != set(product(co.NUSCENES, co.STOP, ("H", "J"))):
            raise ValueError("Street and fog pairs differ")
        if any(set(g) != set(following.ARMS) for g in groups.values()):
            raise ValueError("Incomplete timing group")
        if traces is not None:
            data = following.to_index(
                r
                for r in traces
                if r["policy"] == m
                and r["kind"] == "st"
                and r["phase"] in ("cross", "report")
                and r["arm"] in following.ARMS
            )
            if set(data) != set(by_run):
                raise ValueError("Inconsistent driving and follower traces")
            for key, r in by_run.items():
                if (r["stop"] is not None) != co.accepted(data[key]):
                    raise ValueError("Stopping outcomes differ")
        out[NAMES[m]] = d = {}
        for sec in (1, 2, 3):
            arms = ("g8", f"late{sec}")
            d[sec] = {}
            for fog in ["all", *co.STOP]:
                part = [g for k, g in groups.items() if fog == "all" or k[1] == fog]
                shared = [g for g in part if all(g[a]["baseline"] is not None for a in arms)]
                modes = exposure.MODES if sec == 2 else ("baseline",)
                values = {
                    k: [
                        [sum(g[a][k]["conflict"][pos] for g in shared) for pos in range(10)] for a in arms
                    ]
                    for k in modes
                }
                if not all(
                    0 <= v <= len(shared) * 200 for pair in values.values() for c in pair for v in c
                ):
                    raise ValueError("Position count outside denominator")
                d[sec][fog] = {"pairs": len(shared), "counts": values}
                if traces is not None:
                    valid = [
                        k
                        for k, g in groups.items()
                        if (fog == "all" or fog == k[1])
                        and all(g[a]["baseline"] is not None for a in arms)
                    ]
                    assert len(valid) == len(shared)
                    pairs = ([data[(m, "st", s, f, q, a)]["v"] for a in arms] for s, f, q in valid)
                    d[sec][fog]["difference"] = difference_trace(pairs, sec)
    return out
