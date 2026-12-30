"""Check the four-policy summary, especially the two platoon denominators."""

import unittest

from fogspeed import overview as summary
from visuals.overview_panel import count


class OverviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = summary.overview()

    def test_population(self):
        self.assertEqual(self.data["drives"], 16784)
        self.assertEqual(self.data["per_policy"], dict.fromkeys(summary.cohort.POLICIES, 4196))
        for method, in_band in (("conventional", 3), ("calibrated", 8)):
            chamber = self.data["chamber"][method]
            self.assertEqual((chamber["in_band"], chamber["n"]), (in_band, 17))

    def test_driving_outcomes(self):
        for name, size, original, layer in (
            ("speed_failures", 360, 208, 7),
            ("lateral_failures", 360, 105, 137),
            ("collisions", 320, 45, 0),
        ):
            self.assertEqual(self.data[name], {"orig": original, "g8": layer, "n": size})

    def test_traffic_denominators(self):
        self.assertEqual(
            self.data["safe_platoon_stops"],
            {"neither": 12727, "layer": 18300, "advice": 26738, "both": 36649},
        )
        for group, pairs, replays, report, entry in (
            ("main", 64000, 37000, 6556, 351),
            ("calibrated", 48000, 17800, 3269, 139),
        ):
            traffic = self.data["traffic"][group]
            self.assertEqual((traffic["pairs"], traffic["replays"]), (pairs, replays))
            for time, contacts in (("report", report), ("entry", entry)):
                self.assertEqual(traffic[time], {"contact": contacts, "safe": replays - contacts})
        self.assertEqual(self.data["traffic"]["main"]["standard_at_entry"], 31142)

    def test_invalid_or_unmatched_policy_counts(self):
        def row(n, m, k):
            return {"orig": {"empty": {"failure": (1, n)}}, "g8": {"empty": {"failure": (k, m)}}}

        with self.assertRaisesRegex(ValueError, "sample sizes"):
            summary._total({"a": row(4, 5, 1), "b": row(5, 4, 1)}, "empty", "failure")
        with self.assertRaisesRegex(ValueError, "event count"):
            summary._total({"a": row(2, 2, 3)}, "empty", "failure")

    def test_no_replays(self):
        self.assertEqual(count(0, 1, 0), {"safe": 0, "contact": 0, "meters": None})
        with self.assertRaises(ValueError):
            count(1, 1, 0)


if __name__ == "__main__":
    unittest.main()
