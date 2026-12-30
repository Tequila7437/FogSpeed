"""Standardize vehicle prevalence and distance on the same recorded observer outputs."""

import csv
from pathlib import Path
import numpy as np
from .records import RESULTS
from .reliability import WEATHER

MASS = np.array([0.5, 0.125, 0.125, 0.125, 0.125])
FIELDS = ("weather", "recording", "upper_m", "bin", "frames", "probability_sum", "detections")
BANDS = (0, 20, 40, 60, 90)


def blocks(rows):
    """Return counts, signed residuals by bin, and trigger counts for each recording."""
    if not rows:
        raise ValueError("Empty weather group")
    recordings = sorted({int(r["recording"]) for r in rows})
    where = {k: i for i, k in enumerate(recordings)}
    cells = np.zeros((len(where), len(BANDS), 12))
    seen = set()
    for r in rows:
        i = where[int(r["recording"])]
        s = BANDS.index(int(r["upper_m"]))
        b, n, z = (int(r[k]) for k in ("bin", "frames", "detections"))
        p = float(r["probability_sum"])
        if (i, s, b) in seen or n <= 0 or not 0 <= b < 10 or not 0 <= z <= n:
            raise ValueError("Invalid weather cell")
        if not b / 10 - 1e-14 <= p / n <= (b + 1) / 10 + 1e-14:
            raise ValueError("Probability outside its confidence bin")
        seen.add((i, s, b))
        cells[i, s, 0] += n
        cells[i, s, b + 1] = n * int(s > 0) - p
        cells[i, s, 11] += z
    return cells


def measures(cells):
    """Pool scores within a probability bin before computing its absolute error."""
    x = np.asarray(cells, float)
    if x.ndim != 3 or x.shape[1:] != (5, 12) or not np.isfinite(x).all():
        raise ValueError("Expected samples by strata by observer summaries")
    ok = (x[:, :, 0] > 0).all(axis=1)
    kept = x[ok]
    if not ok.any():
        raise ValueError("No complete sample")
    w = MASS / kept[:, :, 0]
    d = np.einsum("ij,ijk->ik", w, kept[:, :, 1:11])
    rate = 2 * (w[:, 1:] * kept[:, 1:, 11]).sum(axis=1)
    return np.column_stack((abs(d).sum(axis=1), d.sum(axis=1), rate))


def summarize(rows, repeats=2000, seed=20261207):
    x = blocks(rows)
    k = len(x)
    total = x.sum(axis=0, keepdims=True)
    point = measures(total)[0]
    loo = measures(total - x)
    if len(loo) != k:
        raise ValueError("At least two recordings per stratum are required")
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, k, size=(repeats, k))
    multiplicities = np.array([np.bincount(a, minlength=k) for a in draw])
    res = measures((multiplicities @ x.reshape(k, -1)).reshape(-1, 5, 12))
    ci = np.percentile(res, [2.5, 97.5], axis=0)
    estimates = {
        n: dict(
            value=float(point[j]),
            ci=ci[:, j].tolist(),
            leave_one=[float(loo[:, j].min()), float(loo[:, j].max())],
        )
        for j, n in enumerate(("ece", "underestimate", "recall"))
    }
    return dict(
        recordings=k,
        frames=int(total[:, :, 0].sum()),
        counts=total[0, :, 0].astype(int).tolist(),
        skipped=repeats - len(res),
        **estimates,
    )


def read(directory=RESULTS):
    with (Path(directory) / "road_mix.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if {r["weather"] for r in rows} != set(WEATHER):
        raise ValueError("Missing or unknown weather group")
    return {g: summarize([r for r in rows if r["weather"] == g]) for g in WEATHER}


if __name__ == "__main__":
    for group, vals in read().items():
        print(
            group,
            vals["frames"],
            "frames,",
            vals["recordings"],
            "recordings,",
            vals["skipped"],
            "incomplete resamples",
        )
        for name in ("ece", "underestimate", "recall"):
            m = vals[name]
            print(name, f"{m['value']:.4f}", "95% interval", *[f"{v:.4f}" for v in m["ci"]])
