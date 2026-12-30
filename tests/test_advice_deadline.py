import unittest
from fogspeed import advice_deadline as d


class TestDeadline(unittest.TestCase):
    def test_equality_at_update(self):
        self.assertEqual(d.lead_ticks([-1, 0, 1, 3], 2), 1)
        self.assertEqual(d.lead_ticks([0, 2, 2], 1), 3)
        self.assertEqual(d.lead_ticks([], 0), 0)
        self.assertEqual(d.lead_ticks([-1, -2], 0), 0)
        self.assertEqual(d.lead_ticks([3], 1), 0)
        self.assertRaises(ValueError, d.lead_ticks, [1.5], 1)

    def test_stops_and_gaps(self):
        # Image at 1 s, report at 1.7 s.
        stop = dict(report=17, start=[[3, 50]], report_time=[[0, 19], [1, 20], [2, 21], [3, 34], [4, 38]])
        z = d.bound([stop, {}])
        self.assertEqual((z["pairs"], z["replays"]), (400, 200))
        self.assertEqual((z["by_image"], z["by_report"]), (2, 4))
        self.assertEqual((z["observed"], z["max_image"], z["max_report"]), (199, 198, 196))
        self.assertEqual(z["lead_s"], 0.05)
        self.assertEqual((z["at_lead"], z["previous"]), (1, 2))
        self.assertIsNone(d.bound([{}])["lead_s"])

    def test_later_controls(self):
        row = dict(report=12, start=[[0, 30], [2, 39]], report_time=[[1, 1]])
        z = d.bound([row])
        self.assertEqual(z["lead_s"], 0)
        self.assertLess(z["excess"], 0)
        self.assertIsNone(z["previous"])
