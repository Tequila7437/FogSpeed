"""Fit the six simulated sight distances. Requires NumPy and SciPy."""

import math
from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean

from .attribution import read_csv

CHANNELS = {
    "answers": "Alpamayo 1.5 · answers",
    "text": "Alpamayo 1.5 · reasoning text",
    "tracks": "UniAD · tracks",
}
FOG = ("conventional", "calibrated")


@dataclass(frozen=True)
class Fit:
    half: float
    slope: float
    ceiling: float

    @property
    def relative_distance(self):
        return -math.log(self.half) / math.log(50)

    def predict(self, transmission):
        return self.ceiling / (1 + (self.half / transmission) ** self.slope)


def estimate(transmission, retention, ceiling):
    """Fit a sigmoid in log transmission. Fix the ceiling before fitting."""
    import numpy as np
    from scipy.optimize import least_squares

    t, y = np.asarray(transmission, dtype=float), np.asarray(retention, dtype=float)
    if t.ndim != 1 or t.shape != y.shape or len(t) < 3:
        raise ValueError("Need aligned transmission and retention samples")
    if not (np.all((t > 0) & (t <= 1)) and np.all((y >= 0) & (y <= 1)) and 0 < ceiling <= 1):
        raise ValueError("Invalid transmission, retention or ceiling")
    x = np.log(np.maximum(t, 1e-6))

    def residual(p):
        return ceiling / (1 + np.exp(-p[1] * (x - p[0]))) - y

    trials = [
        least_squares(residual, [math.log(start), 1.5], bounds=([math.log(1e-4), 0.05], [0.0, 40.0]))
        for start in (0.02, 0.2, 0.002)
    ]
    result = min(trials, key=lambda r: r.cost)
    if not result.success:
        raise RuntimeError(result.message)
    return Fit(math.exp(result.x[0]), float(result.x[1]), ceiling)


def measurements():
    samples = defaultdict(dict)
    for row in read_csv("sight"):
        key = row["channel"], row["fog"]
        item = int(row["sample"]), int(row["level"])
        if item in samples[key]:
            raise ValueError("Duplicate sight-distance measurement")
        samples[key][item] = int(row["group"]), float(row["transmission"]), float(row["retention"])
    if set(samples) != {(c, f) for c in CHANNELS for f in FOG}:
        raise ValueError("Expected three channels under two fog models")
    for (channel, fog), group in samples.items():
        n, levels, scenes = (44, 6, 44) if channel == "text" else (220, 3, 11)
        if set(group) != {(i, j) for i in range(n) for j in range(levels)}:
            raise ValueError(f"Incomplete {channel} records in {fog} fog")
        if len({g for g, _, _ in group.values()}) != scenes:
            raise ValueError("Unexpected scene count")
        for item, (scene, t, _) in group.items():
            if any(samples[channel, f][item][:2] != (scene, t) for f in FOG):
                raise ValueError("Transmission or scene mismatch between fog conditions")
            if channel == "answers" and samples["tracks", fog][item][:2] != (scene, t):
                raise ValueError("The tracker and question must use the same frames")
    return samples


def fits():
    results = {}
    for (channel, fog), rows in measurements().items():
        _, t, y = zip(*rows.values())
        ceiling = fmean(r for u, r in zip(t, y) if u >= 0.3)
        results[channel, fog] = estimate(t, y, ceiling)
    return results


def report():
    results = fits()
    print("Sight distance as a multiple of meteorological visibility")
    print(f"{'Signal':32}{'Conventional':>15}{'Calibrated':>15}")
    for key, name in CHANNELS.items():
        a, b = [results[key, f].relative_distance for f in FOG]
        print(f"{name:32}{a:15.2f}{b:15.2f}")


if __name__ == "__main__":
    report()
