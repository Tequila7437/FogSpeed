"""Paired open-loop contrasts and the two-order input swap."""

import csv
import gzip
import math
from collections import defaultdict
from statistics import fmean

from .records import RESULTS


def read_csv(name):
    with gzip.open(RESULTS / (name + ".csv.gz"), "rt", encoding="utf8", newline="") as fin:
        yield from csv.DictReader(fin)


def swap_effects(slow_slow, slow_fast, fast_slow, fast_fast):
    """First index = images, second = pose history. Inputs are accelerations."""
    ss, sf, fs, ff = slow_slow, slow_fast, fast_slow, fast_fast
    history = ((sf - ss) + (ff - fs)) / 2
    images = ((fs - ss) + (ff - sf)) / 2
    return ff - ss, history, images


def decompose(rows):
    groups = defaultdict(dict)
    for r in rows:
        key = r["pair"], r["plan"], r["seed"]
        cell = r["image"] + r["history"]
        if cell in groups[key]:
            raise ValueError("Duplicate swap cell")
        groups[key][cell] = float(r["acceleration"])
    by_pair = defaultdict(list)
    for (pair, _, _), cells in groups.items():
        if set(cells) != {"SS", "SF", "FS", "FF"}:
            raise ValueError("Input swap is missing a condition")
        effects = swap_effects(*(cells[k] for k in ("SS", "SF", "FS", "FF")))
        if not math.isclose(effects[1] + effects[2], effects[0], abs_tol=1e-12):
            raise ValueError("Image and history contributions must sum to the total")
        by_pair[pair].append(effects)
    if not by_pair:
        raise ValueError("No matched runs")
    means = [tuple(map(fmean, zip(*values))) for values in by_pair.values()]
    return tuple(map(fmean, zip(*means)))


def contrasts(rows):
    """Mean change from matched clear, constant-speed or same-weather controls."""
    groups = defaultdict(dict)
    for r in rows:
        key = (r["source"], r["position"], r["seed"])
        cell = r["fog"], r["history"]
        if cell in groups[key]:
            raise ValueError("Repeated condition in a matched set")
        groups[key][cell] = float(r["acceleration"])
    expected = {
        (fog, h)
        for fog in ("clear", "S80", "S40", "S20", "S10")
        for h in ("constant", "strong", "step", "accelerating")
    }
    changes = defaultdict(list)
    for (source, _, _), cells in groups.items():
        if set(cells) != expected:
            raise ValueError("Incomplete open-loop match")
        data = "PhysicalAI" if source.startswith("clip-") else "nuScenes"
        for (fog, history), value in cells.items():
            baseline = "clear" if history == "constant" else fog
            changes[data, fog, history].append(value - cells[baseline, "constant"])
    return {key: fmean(values) for key, values in changes.items()}


def report():
    total, history, images = decompose(read_csv("swap"))
    print(f"Junction replay · acceleration gap {total:.3f} m/s²")
    print(
        f"Pose history {history:.3f} m/s² ({history / total:.0%}) · images {images:.3f} m/s² ({images / total:.0%})"
    )
    changes = contrasts(read_csv("history"))
    print("\nMean changes in planned acceleration (m/s²)")
    print(
        f"{'Dataset':12} {'Weather':9} {'Fog':>10} {'Strong decel.':>15} {'Stepped decel.':>16} {'Accel.':>11}"
    )
    for source in ("PhysicalAI", "nuScenes"):
        for fog in ("clear", "S80", "S40", "S20", "S10"):
            a, b, c, d = (
                changes[source, fog, key] for key in ("constant", "strong", "step", "accelerating")
            )
            print(f"{source:12} {fog:9} {a:10.3f} {b:15.3f} {c:16.3f} {d:11.3f}")


if __name__ == "__main__":
    report()
