"""Exercise early termination, both change directions and clustered resampling."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import contact_timing as ct


def mask(ids):
    x = np.zeros(ct.N, bool)
    x[ids] = True
    return dict(any_contact=ct.alert.bt.encode(x), immediate=ct.alert.bt.encode(x))


def row(street="scene-0051", seed="J"):
    return dict(
        policy="ltf",
        street=street,
        fog="S10",
        seed=seed,
        start=mask([1]),
        image=mask([2, 4]),
        report_time=mask([1, 2, 3, 4]),
        times=dict(start=[[1, 30, 1]], report_time=[[1, -20, 1], [2, -14, 1], [3, 0, 4], [4, 12, 3]]),
    )


class ContactTiming(unittest.TestCase):
    def test_events(self):
        data = [row(), dict(policy="ltf", street="scene-0051", fog="S10", seed="H")]
        results = ct.counts(data, True)
        self.assertEqual((results["all_pairs"], results["replays"]), (400, 200))
        self.assertEqual(results["report_time"]["contacts"], 4)
        self.assertEqual(results["report_time"]["by_image"], 2)
        self.assertEqual(results["report_time"]["by_report"], 3)
        self.assertEqual(results["image"]["introduced"], 1)
        self.assertEqual(results["start"]["successes"], 199)
        self.assertIsNone(ct.counts(data[1:], True)["start"]["contact_pct"])
        with self.assertRaises(ValueError):
            ct.counts([row(), row()], True)
        bad = row()
        bad.pop("image")
        with self.assertRaises(ValueError):
            ct.counts([bad], True)
        bad = row()
        bad["times"]["report_time"].pop()
        with self.assertRaises(ValueError):
            ct.counts([bad], True)

    def test_groups(self):
        data = [row(x) for x in ("scene-0051", "scene-0062", "scene-0071")]
        data.append(dict(policy="ltf", street="scene-0071", fog="S10", seed="H"))
        result = ct.contrast(data, "report_time", "log", 256)
        self.assertEqual(result["groups"], 2)
        self.assertEqual(result["by_group"], [3, 6])
        self.assertAlmostEqual(result["all"]["change_pp"], 1.125)
        self.assertAlmostEqual(result["stops"]["change_pp"], 1.5)
        with self.assertRaises(ValueError):
            ct.contrast([data[0], data[-1]], "report_time", "log", 256)


if __name__ == "__main__":
    unittest.main()
