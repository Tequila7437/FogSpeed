import unittest
import numpy as np
from fogspeed import queue as q


class QueueTest(unittest.TestCase):
    def test_location(self):
        y = np.zeros((10,), bool)
        p = np.arange(10.0) * 0.5
        y[0] = True
        self.assertEqual(q.classify(y, p), (1, 1))
        y[1] = True
        self.assertEqual(q.classify(y, p), (11, None))
        y[0] = False
        self.assertEqual(q.classify(y, p), (2, 0))
        with self.assertRaises(ValueError):
            q.classify(~np.ones_like(y), p)

    def test_preceding(self):
        hit = np.full((3, 10), np.nan)
        hit[0, 1] = 0.1
        hit[1, 0] = 0.05
        hit[2, 9] = 0.1
        prev = np.ones_like(hit)
        prev[0, 0] = 0.01
        data = dict(t_crash=hit, traj=[(0, None, prev, None)])
        path = (np.array([0, 0.05, 0.1]), np.array([2.0, 0.0, 0.0]))
        s = q.identify([2, 1, 2], path, data, np.zeros_like(prev))
        self.assertEqual(s, [[0, 2, 1], [1, 1, 0], [2, 10, 0]])

    def test_end(self):
        m = q.co.POLICIES[0]
        trips, rows = [], []
        for j in range(80):
            r = dict(policy=m, kind="st", street=str(j), arm="tight", fog="S20", seed="J")
            rows.append(dict(r))
            trips.append(dict(r, last=200))
        for mode in q.tv.RULES:
            trips[0][mode] = {"first": [200, 201, 301] + [-1] * 197}
            rows[0][mode] = [[0, 1, 1], [1, 4, 0], [2, 11, None]]
        c = q.describe(rows, trips, [m])
        self.assertEqual(c["fixed"]["clear"], [199, 198, 197, 197, 197, 197, 197])
        self.assertEqual(c["ten"]["after"][3], 1)
        self.assertEqual(sum(c["ten"]["stationary_during"]), 1)
        rows[0]["ten"].pop()
        with self.assertRaises(ValueError):
            q.describe(rows, trips, [m])
