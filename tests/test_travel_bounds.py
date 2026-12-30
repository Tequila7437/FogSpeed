import unittest
import numpy as np
from fogspeed import travel_bounds as tb


class TestTravelBounds(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((200, 10))
        self.v = self.x + 5.0
        self.events = np.full_like(self.x, np.nan)
        self.traj = [(i / 20.0, self.x + i / 10.0, self.v, self.x[:, 0]) for i in range(1, 161)]

    def estimate(self):
        sim = {"traj": self.traj, "t_crash": self.events}
        return tb.measure(sim, self.x, self.v, self.x + 3.0)[0]

    def test_time_boundary(self):
        self.events[0, 0] = 4.0
        self.events[0, 1] = 5.0
        self.events[1, 2] = 4.05
        self.events[199, 9] = 8.0
        q = self.estimate()
        self.assertEqual(q["first"], 80)
        self.assertEqual(int(q["4"]["early"], 16).bit_count(), 1)
        self.assertEqual(int(q["8"]["early"], 16).bit_count(), 3)
        self.assertAlmostEqual(q["4"]["mean"], 8.0)
        self.assertAlmostEqual(q["4"]["stopped"], 8.0)
        self.assertAlmostEqual(q["4"]["ceiling"], 8.0 + 12.0 / 200)
        self.assertAlmostEqual(q["8"]["stopped"], 16.0 - (8.0 + 7.9) / 200)
        self.assertAlmostEqual(q["8"]["ceiling"], 16.0 + 72.0 / 200)

    def test_equal_without_contact(self):
        z = self.estimate()
        self.assertIsNone(z["first"])
        self.assertEqual(z["4"]["stopped"], z["4"]["ceiling"])

    def test_invalid(self):
        self.events[2, 3] = 8.05
        with self.assertRaises(ValueError):
            self.estimate()
        self.events[2, 3] = np.nan
        self.traj[14][1][1, 9] = 1.0e5
        with self.assertRaises(ValueError):
            self.estimate()
