"""Acting at capture cannot undo contact on or before that tick."""

import unittest
import numpy as np

from fogspeed import timing_intervals as ti


def record():
    return dict(report=12, report_time=[[0, 9], [1, 10], [2, 11], [3, 24], [4, 25]], start=[[3, 44]])


class TestTimingIntervals(unittest.TestCase):
    def test_boundary(self):
        data = {k: int(v.sum()) for k, v in ti.totals([{}, record()]).items()}
        self.assertEqual(data, dict(pairs=400, stops=200, camera=2, report=4, wait=5, start=1))
        rates = ti.metrics(data)
        self.assertEqual(rates["by_capture_among_contacts"], (2, 5))
        self.assertEqual(rates["by_report_among_stops"], (4, 200))
        self.assertEqual(rates["success_bound_at_capture"], (198, 400))
        self.assertEqual(rates["success_wait"], (195, 400))
        self.assertEqual(rates["gain_over_capture_bound"], (1, 400))

    def test_incomplete_cases(self):
        for row in [
            {"report_time": []},
            {**record(), "report": None},
            {**record(), "report": 8},
            {**record(), "start": [[1, 4], [1, 5]]},
            {**record(), "start": [[200, 1]]},
            {**record(), "start": [[1, 0]]},
        ]:
            with self.assertRaises(ValueError):
                ti.totals([row])
        with self.assertRaises(ValueError):
            ti.group_data([dict(street="scene-0051")])

    def test_zero_is_not_no_observations(self):
        v = ti.ratios(np.array([0, 0, 2, -1]), np.array([1, 0, 4, 4]))
        np.testing.assert_equal(v, np.array([0.0, np.nan, 50.0, -25.0]))
        with self.assertRaises(ValueError):
            ti.ratios(1, -3)

    def test_one_group_has_all_the_contacts(self):
        rows = []
        for i, s in enumerate(ti.cohort.NUSCENES):
            r = record()
            if i:
                r["report_time"] = []
                r["start"] = []
            rows.append(dict(street=s, **r))
        estimates = ti.interval(rows, 200)["rates"]
        self.assertEqual(estimates["contact_wait"]["undefined"], 0)
        self.assertGreater(estimates["by_capture_among_contacts"]["undefined"], 0)
        self.assertIsNone(estimates["by_capture_among_contacts"]["omit"][0])


if __name__ == "__main__":
    unittest.main()
