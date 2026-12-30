"""Test transform selection, shared images and the ±20% error interval."""

import unittest
from fogspeed import visibility_images as images


def observation(v, group=1, fog="S20"):
    return dict(group=group, fog=fog, street="xyz", lin=[v, "" if v else "flat"], enc=[18.0, ""])


class FrameTests(unittest.TestCase):
    def test_inclusive_thresholds_and_failed_readings(self):
        cases = [observation(v, j) for j, v in enumerate((16.0, 24.0, None, 15.99, 24.01))]
        table = images.score(cases, "linear")
        self.assertEqual((table["within"], table["missing"], table["low"], table["high"]), (2, 1, 1, 1))
        self.assertEqual(table["rate"], 40.0)
        self.assertEqual(table["causes"], {"flat": 1})
        self.assertAlmostEqual(table["signed"], 0.0)
        self.assertIsNone(images.score([cases[2]], "linear")["absolute"])

    def test_blind_mode_never_selects_encoded(self):
        for fog in images.FOGS:
            row = observation(13.0, fog=fog)
            self.assertEqual(images.estimate(row, "linear")[0], 13.0)
            self.assertEqual(images.estimate(row, "matched")[0], 13.0 if fog.startswith("LF") else 18.0)
        with self.assertRaises(ValueError):
            images.estimate(row, "unknown")

    def test_count_duplicate_once(self):
        row = observation(20.0)
        self.assertEqual(len(images.unique([row, dict(row, policy="other")])), 1)
        with self.assertRaises(ValueError):
            images.unique([row, dict(row, fog="LF20")])
        with self.assertRaises(ValueError):
            images.unique([row, observation(21.0)])

    def test_road_bootstrap(self):
        rows = [dict(observation(16.0 + v), street=s) for s in images.cohort.NUSCENES for v in (0.0, 9.0)]
        stats = images.score(rows, "linear", True)
        self.assertEqual(stats["ci"], [50.0, 50.0])
        self.assertEqual(stats["omit"], [50.0] * 6)
