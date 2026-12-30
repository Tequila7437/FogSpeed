"""Check the first-conflict transitions against approach-level joint counts."""

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from fogspeed import cohort, pairs, sequence


def check(record, comparison):
    groups = sequence.CATEGORIES
    left, right = comparison["shared_counts"]
    a, b = comparison["joint"]
    n = comparison["shared"] * pairs.FOLLOWERS
    events = np.asarray(record["changes"])
    contacts = np.asarray(record["impacts"])
    if record["approaches"] != comparison["approaches"] or record["shared"] != comparison["shared"]:
        raise ValueError("Approaches do not match")
    for matrix, size in ((events, len(groups)), (contacts, 2)):
        if (
            matrix.shape != (size, size)
            or matrix.dtype.kind not in "iu"
            or np.min(matrix) < 0
            or matrix.sum() != n
        ):
            raise ValueError("Invalid first-conflict transition counts")
    if (
        events[-1, :].sum() != left
        or events[:, -1].sum() != right
        or contacts[1, :].sum() > n - left
        or contacts[:, 1].sum() > n - right
    ):
        raise ValueError("Inconsistent numbers of conflict-free approaches or contacts")
    if record["lost"] != dict(zip(groups[:-1], events[-1, :-1].tolist())) or record["gained"] != dict(
        zip(groups[:-1], events[:-1, -1].tolist())
    ):
        raise ValueError("Transitions do not follow the recorded timing")
    if (
        record["difference"] != b - a
        or record["shared_difference"] != right - left
        or record["composition"] != (b - a) - (right - left)
    ):
        raise ValueError("Difference in joint counts")


class ConflictLinks(unittest.TestCase):
    def test_direction(self):
        def event(count):
            return dict(
                tag=np.r_[[5] * count, [2] * (200 - count)].astype(int), impact=np.zeros(200, bool)
            )

        record = sequence.change({0: event(190), 1: None}, {0: event(176), 1: event(15)})
        pair = dict(shared_counts=[190, 176], joint=[190, 191], shared=1, approaches=2)
        check(record, pair)
        with self.assertRaises(ValueError):
            check(record, dict(pair, shared_counts=[176, 190]))
        with self.assertRaises(ValueError):
            check(dict(record, impacts=[[187, 0], [13, 0]]), pair)
        with self.assertRaises(ValueError):
            check(dict(record, gained=record["lost"]), pair)
        with self.assertRaises(ValueError):
            check(dict(record, difference=-1), pair)

    def test_published_timings(self):
        arms = ("late1", "late2", "late3")
        counts = pairs.summarize(cohort.read(), contrasts=[("g8", k) for k in arms])
        timings = json.loads((cohort.RESULTS / "conflict_times.json").read_bytes())
        self.assertEqual(set(timings), set(cohort.POLICIES))
        for model, group in timings.items():
            self.assertEqual(set(group), set(arms))
            for arm, record in group.items():
                check(record, counts[model]["g8/" + arm])


if __name__ == "__main__":
    unittest.main()
