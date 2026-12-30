"""Test the directions and magnitudes of the time contrasts."""

import unittest
import numpy as np
from fogspeed import action_gain as ag


class TestActionGain(unittest.TestCase):
    def test_exchange_at_constant_rate(self):
        rows = np.zeros((2, 3, 200), dtype=bool)
        rows[0, 0] = True
        rows[1, 1] = True
        rows[:, 2] = True
        p = np.repeat([[50.0, 50.0, 100.0]], 4, axis=0)
        stats = ag.changes(rows, p, p, 1)
        self.assertEqual(stats["win"], [200, 0, 200])
        self.assertEqual(stats["loss"], [200, 0, 0])
        self.assertEqual(stats["ci"], [[0.0, 0.0], [0.0, 0.0], [50.0, 50.0]])
        self.assertEqual(stats["difference"], [0.0, 0.0, 50.0])
