"""Select the lane observer with one complete road recording left out at a time.

Each frame provides a recording, weather, presence label and two log odds per
candidate (in lane, parked). The shared file contains concordance counts and
probability bins, without image paths or recording identifiers.
"""

from bisect import bisect_left, bisect_right
from collections import Counter
from fractions import Fraction
import json
import math
from .records import RESULTS
from .reliability import probabilities, WEATHER

CANDIDATES = ("original", "tuned")
FOG = ("dense", "light")
PATH = RESULTS / "observer_folds.json"


def concordance(scores):
    """Count positive-negative pairs, with two units for a win and one for a tie."""
    positive = [s for s, y in scores if y == 1]
    negative = sorted(s for s, y in scores if y == 0)
    if not positive or not negative or len(scores) != len(positive) + len(negative):
        raise ValueError("Both classes must be present")
    if not all(math.isfinite(s) for s in positive + negative):
        raise ValueError("Nonfinite score")
    units = sum(bisect_left(negative, s) + bisect_right(negative, s) for s in positive)
    return [units, 2 * len(positive) * len(negative)]


def auc(counts):
    win, total = counts
    if not 0 <= win <= total or total <= 0 or total % 2:
        raise ValueError("Invalid concordance counts")
    return Fraction(win, total)


def choose(train):
    """Weight the two fog groups equally and keep the original observer on a tie."""

    def average(name):
        return sum(auc(train[w][name]) for w in FOG) / 2

    difference = average("original") - average("tuned")
    return ("original" if difference >= 0 else "tuned"), difference


def assess(scores):
    """Measure ranking and calibration of the lane question and count braking triggers."""
    counts = concordance([(lane, y) for lane, _, y in scores])
    bins = [[0, 0, 0.0] for _ in range(10)]
    hit = false_alarm = 0
    for (lane, parked, y), p in zip(scores, probabilities([r[0] for r in scores])):
        if not math.isfinite(parked):
            raise ValueError("Nonfinite parked-vehicle score")
        trigger = lane > 0 and parked <= 0.5
        hit += int(trigger and y == 1)
        false_alarm += int(trigger and y == 0)
        b = bins[min(int(p * 10), 9)]
        b[0] += 1
        b[1] += int(y)
        b[2] += float(p)
    return dict(hit=hit, false_alarm=false_alarm, bins=bins, rank=counts)


def leave_out(frames):
    """Each row stores rec, weather, y and an (in lane, parked) pair per candidate."""
    groups = {w: [r for r in frames if r["weather"] == w] for w in WEATHER}
    if sum(map(len, groups.values())) != len(frames):
        raise ValueError("Unknown weather")
    folds, choices = [], {}
    for rec in sorted({r["rec"] for r in frames}):
        train = {
            w: {
                name: concordance([(r[name][0], r["y"]) for r in groups[w] if r["rec"] != rec])
                for name in CANDIDATES
            }
            for w in FOG
        }
        name, _ = choose(train)
        choices[rec] = name
        count = {w: sum(r["rec"] == rec for r in rows) for w, rows in groups.items()}
        folds.append(dict(remaining=train, held=count, selected=name))
    scores = {}
    for w, rows in groups.items():
        scores[w] = {name: assess([(*r[name], r["y"]) for r in rows]) for name in CANDIDATES}
        scores[w]["selected"] = assess([(*r[choices[r["rec"]]], r["y"]) for r in rows])
    return dict(folds=folds, scores=scores)


def summary(data):
    count, choices, gaps = Counter(), Counter(), []
    for fold in data["folds"]:
        name, gap = choose(fold["remaining"])
        if name != fold["selected"] or not sum(fold["held"].values()):
            raise ValueError("Inconsistent fold")
        count.update(fold["held"])
        choices[name] += 1
        gaps.append(gap)
    if not gaps:
        raise ValueError("No recordings")
    result = {}
    for w in WEATHER:
        result[w] = {}
        totals = set()
        for name in (*CANDIDATES, "selected"):
            values = data["scores"][w][name]
            bins = values["bins"]
            if len(bins) != 10 or sum(b[0] for b in bins) != count[w]:
                raise ValueError("Incomplete probability bins")
            for i, (n, pos, p) in enumerate(bins):
                if not 0 <= pos <= n or not n * i / 10 - 1e-10 <= p <= n * (i + 1) / 10 + 1e-10:
                    raise ValueError("Invalid probability bin")
            pos = sum(b[1] for b in bins)
            neg = count[w] - pos
            totals.add((pos, neg))
            if values["rank"][1] != 2 * pos * neg:
                raise ValueError("Pair count disagrees with prevalence")
            if not (0 <= values["hit"] <= pos and 0 <= values["false_alarm"] <= neg):
                raise ValueError("Inconsistent detection count")
            result[w][name] = dict(
                positive=pos,
                negative=neg,
                hit=values["hit"],
                false_alarm=values["false_alarm"],
                auroc=float(auc(values["rank"])),
                ece=math.fsum(abs(b[2] - b[1]) for b in bins) / count[w],
            )
        if len(totals) != 1:
            raise ValueError("Mismatched frames")
        if len(choices) == 1 and result[w][next(iter(choices))] != result[w]["selected"]:
            raise ValueError("Selection and scores disagree")
    return dict(
        recordings=len(gaps),
        frames=sum(count.values()),
        selected=dict(choices),
        range=[float(min(gaps)), float(max(gaps))],
        by_weather=result,
    )


if __name__ == "__main__":
    print(json.dumps(summary(json.loads(PATH.read_text())), indent=2, sort_keys=True, allow_nan=False))
