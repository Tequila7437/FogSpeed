"""Separate the cruising target from speed during the initial slowdown.

Run python -m fogspeed.ramp. The linear reference decelerates from 10 m/s
without a tracking lag. It is a calculation, not another driving trajectory.
"""

from collections import Counter, defaultdict
import json
from statistics import fmean, median
from . import cohort
from .control import target_speed, safe_speed, slowdown
from .warnings import break_even

SCALE = {"low": 0.8, "g8": 1.0, "high": 1.2, "higher": 1.4}


def segment(visibility, factor, velocities):
    vs = safe_speed(visibility)
    vhat = round(factor * visibility, 8)
    vt = target_speed(vhat)
    a = slowdown(vhat, 10.0)
    if not velocities or abs(velocities[0] - 10.0) > 1e-8:
        raise ValueError("Unexpected initial speed")
    window = range(40, min(81, len(velocities)))
    if not window:
        return None
    avg = fmean(velocities[k] for k in window)
    ref = fmean(max(vt, 10.0 - a * k * 0.1) for k in window)
    key = "within"
    if avg > vs:
        if vt > vs:
            key = "target"
        elif ref > vs:
            key = "slowdown"
        else:
            key = "residual"
    return dict(
        target=vt,
        criterion=vs,
        deceleration=a,
        mean=avg,
        linear=ref,
        surplus=avg - vt,
        allowance=vs - vt,
        category=key,
    )


def evaluate(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["kind"] == "nl" and r["phase"] in ("cross", "bias") and r["arm"] in SCALE:
            z = segment(int(r["fog"].lstrip("SLF")), SCALE[r["arm"]], r["v"])
            observed = cohort.events(r)
            assert (z is not None) == bool(observed["assessed"])
            assert (z is not None and z["category"] != "within") == bool(observed["fast"])
            groups[r["arm"], r["fog"]].append((r["street"], r["seed"], z))
    report = {}
    for (arm, fog), block in groups.items():
        if len(block) != 18 or {(s, seed) for s, seed, _ in block} != {
            (s, k) for s in cohort.NINE for k in "HJ"
        }:
            raise ValueError("Incomplete matched set")
        count = Counter(z["category"] if z else "unobserved" for s, seed, z in block)
        unique = {s for s, seed, z in block if z and z["category"] != "within"}
        sample = [z for s, seed, z in block if z]
        values = (
            {
                k: median(z[k] for z in sample)
                for k in ("target", "criterion", "deceleration", "linear", "mean", "allowance", "surplus")
            }
            if sample
            else {}
        )
        report[arm + "/" + fog] = dict(
            counts=dict(count), streets_with_excess=len(unique), medians=values
        )
    return report


def threshold(visibility):
    """First crossing of the full 41-sample mean for an ideal linear slowdown."""
    lo, hi = 1.0, break_even(visibility)
    if visibility not in (10, 20, 40):
        raise ValueError("Use a tested visibility")

    def excess(q):
        v = q * visibility
        rate, goal = slowdown(v, 10.0), target_speed(v)
        return fmean(max(10.0 - rate * k / 10, goal) for k in range(40, 81)) - safe_speed(visibility)

    if not (excess(lo) < 0 and excess(hi) >= -1e-10):
        raise ValueError("Unbracketed criterion")
    # Over this interval the target increases and the clipping preserves
    # monotonicity of the nonincreasing rate. The mean cannot decrease.
    for _ in range(62):
        mid = (lo + hi) / 2
        if excess(mid) < 0:
            lo = mid
        else:
            hi = mid
    assert abs(excess(hi)) < 1e-9
    return hi


if __name__ == "__main__":
    rows = cohort.read()
    cohort.check(rows)
    for v in (10, 20, 40):
        print(v, "target crossing", break_even(v), "window crossing", threshold(v))
    for m in cohort.POLICIES:
        print(m, json.dumps(evaluate([r for r in rows if r["policy"] == m]), indent=2))
