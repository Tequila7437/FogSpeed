import unittest

from fogspeed import arrival


class TestArrival(unittest.TestCase):
    @staticmethod
    def approach(a):
        v = [6.0] * 8 + [6.0 - a * 0.1 * i for i in range(1, 6)]
        gap = 6.5 - 3.0 + a / 8.0
        return (
            dict(v=v[:-1], final_speed=v[-1], report=7, report_gap=6.5),
            dict(report=7, gaps=[10.7, 6.5, gap]),
        )

    def test_constant_braking(self):
        info = arrival.describe(*self.approach(3.0))
        self.assertAlmostEqual(info["capture"], 4.7)
        self.assertAlmostEqual(info["report"], 0.5)
        self.assertAlmostEqual(info["later"], 0.5)
        self.assertAlmostEqual(info["deceleration"], 3.0)

    def test_slow_response(self):
        info = arrival.describe(*self.approach(1.0))
        self.assertLess(info["later"], 0.0)
        self.assertAlmostEqual(info["deceleration"], 1.0)
        self.assertEqual(arrival.counts([info, None]), dict(reports=1, no_report=1, lost_after_report=1))

    def test_ended_and_missing(self):
        r, d = self.approach(3.0)
        r.update(v=r["v"][:8], final_speed=5.7)
        with self.assertRaises(ValueError):
            arrival.describe(r, d)
        d["gaps"][-1] = None
        self.assertIsNone(arrival.describe(r, d)["later"])
        r.update(report=None, report_gap=None)
        d.update(report=None, gaps=[])
        self.assertIsNone(arrival.describe(r, d))

    def test_late_observation(self):
        row, geo = self.approach(3.0)
        geo["gaps"][1] = row["report_gap"] = 5.0
        self.assertEqual(arrival.counts([arrival.describe(row, geo)])["lost_during_delay"], 1)
        row["report"] = geo["report"] = 8
        with self.assertRaises(ValueError):
            arrival.describe(row, geo)
        with self.assertRaises(ValueError):
            arrival.summarize([], [])


if __name__ == "__main__":
    unittest.main()
