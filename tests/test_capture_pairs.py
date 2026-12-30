"""Pair first contacts, including exact image and report times."""

import unittest

from fogspeed import capture_pairs as p


class CaptureWindows(unittest.TestCase):
    def test_contact_at_boundary(self):
        a = {"report": 12, "report_time": [[0, 10], [1, 24], [2, 25]]}
        b = {"report": 17, "report_time": [[0, 11], [1, 20], [2, 35]]}
        w = p.tally([(a, b)])
        self.assertEqual(w["capture_time"]["median_change_s"], 0.5)
        self.assertEqual(w["capture"], dict(conventional=1, calibrated=2, new=1, removed=0))
        self.assertEqual(w["shared"], dict(conventional=1, calibrated=0, new=0, removed=1))
        self.assertEqual(w["report"], dict(conventional=2, calibrated=2, new=0, removed=0))
        self.assertEqual(p.tally([(b, a)])["extra"]["conventional"], 2)
        self.assertEqual(p.tally([(a, a)])["extra"]["calibrated"], 0)

    def test_no_shared_stop(self):
        w = p.tally([({}, {"report_time": [], "report": 7})])
        self.assertEqual(w["qualifying"], [0, 1])
        self.assertEqual(w["matched"], 0)
        self.assertNotIn("capture", w)

    def test_unusable_times(self):
        for pairs in ([[0, 1], [0, 2]], [[0, 0]], [[200, 1]], [[1, 2401]]):
            with self.assertRaises(ValueError):
                p.before({"report": 7, "report_time": pairs}, 0)
        with self.assertRaises(ValueError):
            p.before({"report": 7, "report_time": []}, 1)


if __name__ == "__main__":
    unittest.main()
