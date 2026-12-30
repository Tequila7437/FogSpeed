import math
import unittest

from fogspeed import braking_room as br


class ReportingTest(unittest.TestCase):
    def test_boundary(self):
        self.assertTrue(br.room(3.8, 3.0, 10)["reserve"])
        self.assertFalse(br.room(math.nextafter(3.8, 0.0), 3.0, 10)["reserve"])
        self.assertTrue(br.room(1.5, 3.0, 10)["instant"])
        self.assertFalse(br.room(1.499, 3.0, 10)["instant"])
        self.assertTrue(br.room(0.5, 0.0, 10)["reserve"])
        self.assertFalse(br.room(0.499, 0.0, 10)["reserve"])
        for v in (10, 20, 40):
            speed = br.target_speed(v)
            g = 0.49 * 0.766 * v - 1.5
            self.assertAlmostEqual(g, 0.5 + 0.6 * speed + speed**2 / 6)
            self.assertTrue(br.room(g + 0.001, speed, v)["both"])
            self.assertFalse(br.room(g + 0.001, speed + 0.001, v)["both"])
            self.assertFalse(br.room(g - 0.001, speed, v)["both"])
        for x in (math.inf, math.nan, -1.0):
            with self.assertRaises(ValueError):
                br.room(x, 2.0, 20)
            with self.assertRaises(ValueError):
                br.room(5.0, x, 20)

    def test_first_report(self):
        r = dict(
            kind="st",
            report=1,
            v=[10.0, 3.0],
            fog="S10",
            report_gap=4.0,
            outcome="stopped",
            signed=1.0,
            gap=0.9,
        )
        self.assertEqual(br.evaluate(r, 3.0)["reserve_stop"], 1)
        self.assertEqual(br.evaluate(r, 0.0)["ahead"], 0)
        self.assertEqual(br.evaluate(r, -1.0)["reserve"], 0)
        with self.assertRaises(ValueError):
            br.evaluate(r, None)
        r["report"] = None
        with self.assertRaises(ValueError):
            br.evaluate(r, 4.0)
        r["report_gap"] = None
        self.assertFalse(br.evaluate(r, None)["reports"])
        with self.assertRaises(ValueError):
            br.index([], [])
