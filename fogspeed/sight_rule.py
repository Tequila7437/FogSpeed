"""Rescore the same speed traces using the four sight distances in Section S5-B.

Run python -m fogspeed.sight_rule from the repository root.
No trajectories are regenerated and a missing speed window never counts as a measured speed.
"""

from collections import Counter
from statistics import fmean

from . import cohort


def decisions(speeds, fog):
    """Return the stop flag and four excessive-speed flags for a recorded trace."""
    if not speeds or fog not in cohort.FOG:
        raise ValueError("An empty trace or unknown fog setting cannot be scored.")
    window = speeds[40:81]
    stopped = min(speeds) < 0.5
    if not window:
        return stopped, None
    v = fmean(window)
    visibility = float(fog.lstrip("SLF"))
    needed = (1.5 + 0.5 * v + v**2 / 6) / visibility
    ratios = (0.375, 0.66 * 0.766, 0.77, 0.96 if fog.startswith("S") else 0.51)
    return stopped, tuple(needed > r for r in ratios)


def count(rows):
    total = Counter()
    for row in rows:
        stop, fast = decisions(row["v"], row["fog"])
        family = "calibrated" if row["fog"].startswith("L") else "conventional"
        total["runs"] += 1
        total["stop"] += int(stop)
        total["measured"] += int(fast is not None)
        for i in range(4):
            above = fast is not None and fast[i]
            total[f"fast{i}"] += int(above)
            total[f"failure{i}"] += int(stop or above)
        if fast is not None:
            total[family + "_measured"] += 1
            total[family + "_new"] += int(fast[1] and not fast[3])
            total[family + "_reverse"] += int(fast[3] and not fast[1])
    return total


def evaluate(rows, phase="cross"):
    if phase not in ("confirm", "cross"):
        raise ValueError("Use one of the two matched protocols.")
    subset = [r for r in rows if r["phase"] == phase and r["kind"] == "nl"]
    result = {}
    for model in cohort.POLICIES:
        for arm in cohort.PAIRS:
            group = [r for r in subset if r["policy"] == model and r["arm"] == arm]
            planned = {k for k in cohort.manifest(phase) if k[1] == "nl" and k[4] == arm}
            if len(group) != len(planned) or {cohort.identity(r) for r in group} != planned:
                raise ValueError(f"Missing or duplicate trace for {model} {arm}")
            result[(model, arm)] = count(group)
    return result


def check():
    assert decisions([6.0] * 40, "S20") == (False, None)
    assert decisions([1.0] * 40 + [6.0], "S20") == (False, (True, True, False, False))
    assert decisions([6.0] * 82, "LF20") == (False, (True, True, False, True))
    assert decisions([0.5] * 40 + [5.0] * 41 + [99.0], "S20") == (False, (True, False, False, False))
    assert decisions([0.1] + [4.0] * 81, "LF20") == (True, (False,) * 4)
    try:
        evaluate([])
    except ValueError:
        pass
    else:
        raise AssertionError("Missing records accepted")
    print("PASS speed window, sight distance, direction, early exit and missing records")


if __name__ == "__main__":
    check()
    for (policy, name), result in evaluate(cohort.read()).items():
        print(policy, name, dict(result))
