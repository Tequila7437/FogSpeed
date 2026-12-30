import unittest
import numpy as np
from fogspeed import contact_curve as c


class CurveTests(unittest.TestCase):
    def test_first_strike(self):
        positions = np.array([0.0, 0.0, 0.0])
        x = np.array([[-5.0, -10.0], [-4.0, -8.0], [-5.0, -9.0], [-9.0, -13.0]])
        y = np.array([[-4.0, -12.0], [-4.0, -8.0], [-4.0, -8.0], [-5.0, -10.0]])
        when, who = c.events([(x, 0), (y, 0)], positions, 4.0)
        self.assertEqual(when.tolist(), [2, 1, 1, 1])
        self.assertEqual(who.tolist(), [1, 11, 2, 2])

    def test_denominator_and_boundaries(self):
        d = c.count(
            [
                dict(start=[[1, -2, 1], [3, 10, 8]], report_time=[[0, -2, 2], [1, 0, 4], [4, 0, 1]]),
                dict(start=[], report_time=[]),
            ]
        )
        self.assertEqual(d["n"], 400)
        self.assertEqual(d["tick"], [-2, 0, 10])
        self.assertEqual(d["start"], [1, 1, 2])
        self.assertEqual(d["report_time"], [1, 3, 3])
        self.assertEqual(d["earlier_by_place"][1:3], [1, 1])
        self.assertEqual((d["avoided"], d["opposite"]), (2, 1))
        with self.assertRaises(ValueError):
            c.count([])
