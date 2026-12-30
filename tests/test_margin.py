import unittest
import numpy as np
from fogspeed import margin as mm


class MarginTest(unittest.TestCase):
    def test_braking(self):
        base = dict(v0=np.full(3, 6.8), rvis=np.array([13.61, 13.6, 13.59]), tau=np.ones(3))
        self.assertEqual(mm.short(base).tolist(), [False, False, True])
        base["tau"][1] = 0.0
        with self.assertRaises(ValueError):
            mm.short(base)

    def test_exact_driver(self):
        sign = np.array([[False, True], [True, True], [False, False]])
        hits = [[0, 30, 1, 0], [1, 70, 2, 1], [2, 82, 3, None]]
        a = mm.margin_counts(sign, hits)
        self.assertEqual(a.tolist(), [[1, 3], [1, 3], [2, 2], [1, 1], [1, 3]])
        self.assertEqual(mm.margin_counts(sign, []).tolist(), [[0, 3], [0, 3], [0, 2], [0, 1], [0, 0]])
        hits[0][2] = 2
        self.assertEqual(mm.margin_counts(sign, hits)[:2].tolist(), [[2, 3], [0, 3]])
