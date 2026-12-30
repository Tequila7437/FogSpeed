"""Compare visibility-based advice with random choices of fixed speed limits.

Run python3 -m fogspeed.fixed_comparison. Each fixed option has the same
probability on every approach. The probabilities maximize the comparator's
expected outcome on the observed sample, including in each resample.
"""

import json
from itertools import combinations
import numpy as np

from . import limits as lm, roads


OPTIONS = (*lm.GRID, *lm.VIS, "fixed")
METHODS = OPTIONS + ("ten",)
DRIVERS = 200
SEED = 2026122907
EPS = 1.0e-10


def best(x, y, target):
    """Maximize mean y subject to mean x >= target over discrete mixtures.

    Every optimum can be attained at one option or on a segment between two.
    Each row describes one original or resampled population.
    """
    x, y, target = (np.asarray(z, float) for z in (x, y, target))
    if x.ndim != 2 or x.shape != y.shape or target.shape != (len(x),) or x.shape[1] == 0:
        raise ValueError("Expected paired options with one constraint per population")
    if any(not np.isfinite(q).all() for q in (x, y, target)):
        raise ValueError("Missing observations")
    feasible = np.where(x + EPS >= target[:, None], y, -np.inf)
    left = feasible.argmax(axis=1)
    right = left.copy()
    score = feasible.max(axis=1)
    share = np.zeros(len(x))
    for i, j in combinations(range(x.shape[1]), 2):
        dx = x[:, j] - x[:, i]
        w = np.divide(target - x[:, i], dx, out=np.zeros_like(dx), where=abs(dx) > EPS)
        trial = y[:, i] + w * (y[:, j] - y[:, i])
        take = (w > 0.0) & (w < 1.0) & (trial > score + EPS)
        score[take] = trial[take]
        left[take], right[take], share[take] = i, j, w[take]
    return score, left, right, share


def contrast(point, samples, threshold, outcome):
    scores, i, j, frac = best(
        point[None, :-1, threshold], point[None, :-1, outcome], point[None, -1, threshold]
    )
    trial = best(samples[:, :-1, threshold], samples[:, :-1, outcome], samples[:, -1, threshold])[0]
    ok = np.isfinite(trial)
    result = dict(infeasible_draws=int((~ok).sum()), mixture=None)
    if not np.isfinite(scores[0]):
        return result
    mix = np.zeros(len(OPTIONS))
    mix[i[0]] += 1 - frac[0]
    mix[j[0]] += frac[0]
    xy = mix @ point[:-1]
    if (
        abs(mix.sum() - 1) > EPS
        or xy[threshold] + EPS < point[-1, threshold]
        or abs(xy[outcome] - scores[0]) > EPS
    ):
        raise ArithmeticError("Inconsistent speed mixture")
    result.update(
        mixture={k: float(w) for k, w in zip(OPTIONS, mix) if w > 0},
        meters=float(xy[0]),
        success_percent=float(xy[1]),
        difference=float(point[-1, outcome] - xy[outcome]),
    )
    if len(ok) and ok.all():
        result["interval"] = np.percentile(samples[:, -1, outcome] - trial, [2.5, 97.5]).tolist()
    return result


def population(rows):
    groups = roads.units(lm.co.NUSCENES, "log")[0]
    where = {key: g for g, block in enumerate(groups) for key in block}
    totals = np.zeros((len(groups), DRIVERS, len(METHODS), 2))
    counts = np.zeros((len(groups), 2), dtype=int)
    for row in rows:
        g = where[row["street"]]
        counts[g, 1] += 1
        if "ten" not in row:
            continue
        counts[g, 0] += 1
        for j, name in enumerate(METHODS):
            meters, free, _ = lm.values(row[name])
            totals[g, :, j, 0] += meters
            totals[g, :, j, 1] += free
    return totals, counts


def estimates(totals, counts, copies, teams):
    """Keep unsuccessful approaches in the success denominator only."""
    n = len(copies)
    total = copies @ counts
    usable = total[:, 0] > 0
    z = np.zeros((n, totals.shape[2], 2))
    for g, item in enumerate(totals):
        # Resample each ten-driver team jointly across roads and conditions.
        pairs = (teams @ item.reshape(DRIVERS, -1)).reshape(z.shape)
        z += copies[:, g, None, None] * pairs
    z[usable] /= DRIVERS * total[usable, None, :]
    z[:, :, 1] *= 100
    return z[usable]


def compare(rows, draws=10000):
    data, count = population(rows)
    g = len(count)
    if count[:, 0].sum() == 0:
        raise ValueError("No qualifying stop")
    point = estimates(data, count, np.ones((1, g)), np.ones((1, DRIVERS)))[0]
    rng = np.random.default_rng(SEED)
    copies = rng.multinomial(g, np.full(g, 1 / g), size=draws)
    teams = rng.multinomial(DRIVERS, np.full(DRIVERS, 1 / DRIVERS), size=draws).astype(float)
    samples = estimates(data, count, copies, teams)
    stop, n = map(int, count.sum(0))
    distance = contrast(point, samples, 0, 1)
    success = contrast(point, samples, 1, 0)
    if len(samples) < draws:
        for result in (distance, success):
            result.pop("interval", None)
    values = {
        k: dict(
            meters=float(q[0]),
            successes=int(round(q[1] * n * DRIVERS / 100)),
            success_percent=float(q[1]),
        )
        for k, q in zip(METHODS, point)
    }
    return dict(
        pairs=n * DRIVERS,
        replays=stop * DRIVERS,
        estimates=values,
        draws=draws,
        empty_draws=int(draws - len(samples)),
        at_least_as_far=distance,
        at_least_as_successful=success,
    )


def report(rows, source, draws=10000):
    lm.validate(rows, source, lm.co.POLICIES)
    output = {}
    for law in lm.LAWS:
        all_rows = [v for v in rows if v["law"] == law]
        output[law] = {"all": compare(all_rows, draws)}
        for model in lm.co.POLICIES:
            output[law][model] = compare([r for r in all_rows if r["policy"] == model], draws)
    return output


if __name__ == "__main__":
    print(json.dumps(report(lm.read(), lm.co.read()), indent=2, allow_nan=False))
