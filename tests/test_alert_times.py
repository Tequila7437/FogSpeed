import unittest
import numpy as np

from fogspeed import alert_times as t


class ContactTimes(unittest.TestCase):
    def test_report_boundary(self):
        x = np.array([1, 2, 5, -1, 4])
        earlier = np.array([0, 0, 0, 1, 1], bool)
        pre, new, reverse = t.classify(x, earlier, 2)
        self.assertEqual(pre.tolist(), [True, True, False, False, False])
        self.assertEqual(new.tolist(), [True, True, True, False, False])
        self.assertEqual(reverse.tolist(), [False, False, False, True, False])
        with self.assertRaises(ValueError):
            t.classify(x * 0, earlier, 2)

    def test_positions(self):
        x0 = np.array([[-4.0, -12.0], [-5.0, -10.0], [-6.0, -13.0]])
        x1 = np.array([[-4.0, -11.0], [-5.0, -9.0], [-5.0, -10.0]])
        path = [(x0, 0), (x1, 0)]
        self.assertEqual(t.first_tick(path, [0.0, 0.0, 0.0], 4.0).tolist(), [1, 2, -1])
