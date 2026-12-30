import unittest
from itertools import product
import numpy as np
from fogspeed import shared_visibility as sv


class VisibilityTest(unittest.TestCase):
    def test_estimates(self):
        self.assertEqual([sv.estimate(20, k) for k in ("low", "g8", "high", "higher")], [16, 20, 24, 28])
        self.assertEqual(sv.estimate(40, "higher"), 56)
        with self.assertRaises(ValueError):
            sv.estimate(12, "low")

    def test_factorial(self):
        t = sv.co.POLICIES[0]
        records = {}
        for s, f, h, a in product(sv.co.NUSCENES, sv.co.STOP, "HJ", sv.SCALE):
            row = {}
            for mode in sv.conditions(a):
                count = {
                    ("g8", "g8"): 150,
                    ("g8", "high"): 130,
                    ("high", "g8"): 160,
                    ("high", "high"): 110,
                }.get((a, mode), 0)
                row[mode] = dict(joint=sv.bt.encode(np.arange(200) < count))
            records[t, "st", s, f, h, a] = row
        n, y = sv.matrix(records, [t], "high", "joint")
        scores = sv.contrast(n, y, 20)
        self.assertEqual(scores["cases"], 16000)
        self.assertEqual(scores["outcomes"], [12000, 12800, 10400, 8800])
        self.assertEqual(scores["shared_minus_ego"]["change"], -0.25)
        self.assertEqual(scores["followers_minus_accurate"]["change"], -0.10)
        self.assertEqual(scores["interaction"]["change"], -0.15)
        low, high = scores["interaction"]["ci"]
        self.assertLess(low, -0.15)
        self.assertGreater(high, -0.15)
        pure = np.zeros_like(y)
        pure[1] = n[:, None]
        trial = sv.contrast(n, pure, 20)
        self.assertEqual(trial["interaction"]["ci"], [-1.0, -1.0])
        for r in records.values():
            r.clear()
        n, y = sv.matrix(records, [t], "high", "joint", 20)
        self.assertEqual((n.sum(), y.sum()), (40, 0))
