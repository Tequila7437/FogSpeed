"""Marginal distributions, reaction time assignments and timing limits."""

import math
from statistics import NormalDist
import unittest
import numpy as np
from fogspeed import driver_dependence as m


class TestDriverDependence(unittest.TestCase):
    def test_permutation(self):
        sight = np.array([[5.0, 1.0, 4.0], [3.0, 2.0, 6.0]])
        t = np.array([[0.3, 0.2, 0.4], [0.6, 0.5, 0.1]])
        for name, target in (
            ("short_slow", (7.0 - sight) / 10),
            ("short_fast", sight / 10),
            ("original", t),
        ):
            assigned = m.allocate(sight, t, name)
            np.testing.assert_array_equal(assigned, target)
            np.testing.assert_array_equal(np.sort(assigned.ravel()), np.sort(t.ravel()))
        self.assertRaises(ValueError, m.allocate, np.ones_like(sight), t, "short_fast")
        self.assertRaises(ValueError, m.allocate, sight, t, "invalid")

    def test_reaction_time_threshold(self):
        for visibility in (10, 20, 40):
            speed = m.conservative(visibility)
            r = 0.64 * math.log(20) * visibility / math.log(50)
            time = r / speed - speed / 6.8
            self.assertAlmostEqual(NormalDist(0.17, 0.44).cdf(math.log(time)), 0.995)
            self.assertLess(speed, m.budget.limit(visibility, 10))

    def test_contact_bound(self):
        def flags(n):
            return m.encode(np.arange(200) < n)

        group = {
            "wait": dict(strike=flags(3), by_image=flags(2), meters=8.0),
            "start": dict(strike=flags(1), meters=5.0),
            "conservative": dict(strike=flags(0), meters=4.0),
        }
        q = {k: group for k in m.ORDERS}
        data = m.summarize([q, {}])
        self.assertEqual((data["replays"], data["pairs"]), (200, 400))
        self.assertEqual(data["original"]["max_image"], 198)
        self.assertEqual(data["short_slow"]["gain"], 0.5)
        self.assertEqual(data["short_fast"]["excess"], 0.25)
        self.assertEqual(m.summarize([{}]), dict(pairs=200, replays=0))


if __name__ == "__main__":
    unittest.main()
