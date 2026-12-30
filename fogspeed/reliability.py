"""Reliability of the in-lane vehicle question on recorded road images."""

import csv
import math
from pathlib import Path

import numpy as np

from .records import RESULTS

WEATHER = ("dense", "light", "clear")
RANGES = (3, 20, 40, 60, 90, 150)


def probabilities(log_odds):
    x = np.asarray(log_odds, float)
    if not np.all(np.isfinite(x)):
        raise ValueError("Log odds must be finite")
    return np.exp(-np.logaddexp(0, -x))


def calibration(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    if not (p.ndim == 1 and p.shape == y.shape and p.size and bins > 0):
        raise ValueError("Expected nonempty, aligned observations")
    if not (np.all((p >= 0) & (p <= 1)) and np.isin(y, (0, 1)).all()):
        raise ValueError("Invalid probability or label")
    ids = np.minimum((p * bins).astype(int), bins - 1)
    points = []
    for i in range(bins):
        m = ids == i
        if m.any():
            points.append(
                dict(bin=i, n=int(m.sum()), probability=float(p[m].mean()), frequency=float(y[m].mean()))
            )
    return points, ece(points)


def ece(points):
    total = sum(int(row["n"]) for row in points)
    if not total:
        raise ValueError("No observations")
    return (
        math.fsum(int(r["n"]) * abs(float(r["probability"]) - float(r["frequency"])) for r in points)
        / total
    )


def interval(weights, x, mask):
    w = weights[:, mask]
    count = w.sum(axis=1)
    if not mask.any() or not np.any(count):
        return None
    means = (w @ x[mask])[count > 0] / count[count > 0]
    return np.percentile(means, [2.5, 97.5]).tolist()


def evaluate(rows, repeats=2000, seed=20261207):
    """Rows must provide recording, label, question scores and positive distance in metres."""
    recordings, index = np.unique([r["rec"] for r in rows], return_inverse=True)
    rng = np.random.default_rng(seed)
    k = len(recordings)
    counts = np.asarray([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(repeats)])
    weights = counts[:, index]
    distance = np.asarray([float(r["D"]) if r["D"] else np.nan for r in rows])
    y = np.asarray([int(r["y"]) for r in rows])
    if not np.array_equal(np.isfinite(distance), y == 1):
        raise ValueError("Missing or unexpected vehicle distances")
    q0 = np.asarray([float(r["Q0"]) for r in rows])
    q2 = np.asarray([float(r["Q2"]) for r in rows])
    p = probabilities(q0)
    trigger = (q0 > 0) & (q2 <= 0.5)
    points, err = calibration(p, y)
    ids = np.minimum((p * 10).astype(int), 9)
    residual = np.eye(10)[ids] * (p - y)[:, None]
    resampled = np.abs(weights @ residual).sum(axis=1) / weights.sum(axis=1)
    for point in points:
        m = ids == point["bin"]
        point["recordings"] = len(np.unique(index[m]))
        point["ci95"] = interval(weights, y, m) if point["recordings"] >= 3 else None
    pos, neg = q0[y == 1], q0[y == 0]
    greater = pos[:, None] > neg[None, :]
    ties = pos[:, None] == neg[None, :]
    rates = {}
    for label, selection in (("query", q0 > 0), ("gate", trigger)):
        rates[label] = [int((selection & (y == target)).sum()) for target in (1, 0)]
    by_distance = []
    for lo, hi in zip(RANGES, RANGES[1:]):
        m = (distance > lo) & (distance <= hi)
        if not m.any():
            continue
        nr = len(np.unique(index[m]))
        by_distance.append(
            dict(
                lower=lo,
                upper=hi,
                n=int(m.sum()),
                recordings=nr,
                probability=float(p[m].mean()),
                hits=int(trigger[m].sum()),
                ci95=interval(weights, p, m) if nr >= 3 else None,
            )
        )
    near, far = distance <= 40, distance > 40
    differences = None
    if near.any() and far.any():
        valid = (weights[:, near].sum(1) > 0) & (weights[:, far].sum(1) > 0)
        if valid.any():
            low, high = [
                np.average(
                    np.broadcast_to(p[m], (valid.sum(), m.sum())), axis=1, weights=weights[valid][:, m]
                )
                for m in (near, far)
            ]
            differences = dict(
                near=float(p[near].mean()),
                far=float(p[far].mean()),
                n_near=int(near.sum()),
                n_far=int(far.sum()),
                change=float(p[far].mean() - p[near].mean()),
                ci95=np.percentile(high - low, [2.5, 97.5]).tolist(),
                draws=int(valid.sum()),
            )
    return dict(
        n=len(rows),
        positives=len(pos),
        negatives=len(neg),
        recordings=k,
        auc=float(greater.mean() + 0.5 * ties.mean()),
        rates=rates,
        ece=err,
        ci95=np.percentile(resampled, [2.5, 97.5]).tolist(),
        ece5=calibration(p, y, 5)[1],
        ece15=calibration(p, y, 15)[1],
        reliability=points,
        distance=by_distance,
        far_minus_near=differences,
    )


def report(directory=RESULTS):
    with (Path(directory) / "reliability.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    for condition in WEATHER:
        points = [r for r in rows if r["weather"] == condition]
        n = sum(int(p["n"]) for p in points)
        print(f"{condition:6} {n:4} images, expected calibration error {ece(points):.3f}")


if __name__ == "__main__":
    report()
