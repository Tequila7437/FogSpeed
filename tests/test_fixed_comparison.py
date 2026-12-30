"""Check the travel and contact comparisons on constructed platoons."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import fixed_comparison as m


class TravelConstraint(unittest.TestCase):
    def test_interior_edge_and_infeasible(self):
        x = [[2, 3, 6], [6, 2, 3], [2, 2, 3], [1, 4, 6], [0, 1, 3], [4, 4, 4]]
        y = [[8, 1, 4], [4, 8, 1], [1, 4, 1], [5, 6, 7], [8, 2, 4], [8, 2, 4]]
        v, i, j, f = m.best(x, y, [3, 3, 2, 4, 4, 4])
        np.testing.assert_allclose(v, [7, 7, 4, 7, -np.inf, 8])
        self.assertEqual((i[0], j[0], f[0]), (0, 2, 0.25))
        self.assertAlmostEqual(f[1], 0.75)
        for a, b, t in [([[1]], [[1]], [np.nan]), ([[2]], [[1, 4]], [1]), ([1], [2], 1)]:
            self.assertRaises(ValueError, m.best, a, b, t)

    def test_different_denominators(self):
        names = m.lm.co.NUSCENES
        field = dict(meters=[2.0] * 200, strike="0" * 50, conflict="0" * 50)
        data = []
        for street in names:
            full = {z: field for z in m.METHODS}
            full["ten"] = dict(field, meters=[3.0] * 200, strike="f" * 25 + "0" * 25)
            data += [dict(street=street, **full), dict(street=street)]
        r = m.compare(data, 20)
        self.assertEqual(r["pairs"], 4000)
        self.assertEqual(r["replays"], 2000)
        self.assertEqual(r["estimates"]["ten"], dict(meters=3.0, successes=1000, success_percent=25.0))
        self.assertIsNone(r["at_least_as_far"]["mixture"])
        self.assertEqual(r["at_least_as_far"]["infeasible_draws"], 20)
        self.assertEqual(r["at_least_as_successful"]["difference"], 1.0)
        self.assertRaises(ValueError, m.compare, data[1::2])

    def test_road_and_team_weights(self):
        a = np.zeros((2, 200, 1, 2))
        a[0, 0, 0, :] = [5, 1]
        a[1, 1, 0, :] = [30, 0]
        teams = np.zeros((2, 200))
        teams[0, 0], teams[1, 1] = 200, 200
        out = m.estimates(a, np.array([[1, 2], [2, 3]]), np.array([[2, 0], [1, 1]]), teams)
        np.testing.assert_allclose(out[:, 0], [[5, 50], [10, 0]])


if __name__ == "__main__":
    unittest.main()
