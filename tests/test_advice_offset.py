"""Clipping, timing and speed limits for the two advisory rules."""

import unittest
import math
from fogspeed import advice_offset as a


class TestTiming(unittest.TestCase):
    def test_action_ticks(self):
        self.assertEqual(a.ticks(7)[0], 0)
        self.assertEqual([a.when(57, d) for d in [-480, -100, -5, 0, 6, 14]], [0, 0, 95, 100, 106, 114])
        self.assertEqual(len(a.OFFSETS), 107)
        for bad in (None, 6, 9, 247):
            with self.assertRaises(ValueError):
                a.when(bad, 0)
        with self.assertRaises(ValueError):
            a.when(57, 3)

    def test_stopping_sight_distance(self):
        for v in [10, 20, 40]:
            u = a.cap(v, "standard")
            d = 1.14 * math.log(20.0) / math.log(50.0) * v
            self.assertAlmostEqual(u * 2.5 + u**2 / 6.8, d)
            self.assertLessEqual(u, 10.0)
            self.assertAlmostEqual(a.budget.shortfall(a.cap(v, "ten"), v), 0.005)

    def test_failed_stop_has_no_replay(self):
        r = dict(
            policy="sample",
            street="street",
            fog="S10",
            report=None,
            seed="H",
            signed=-1.0,
            gap=0.1,
            outcome="collision_lead",
        )
        self.assertEqual(a.replay(r), {k: r[k] for k in a.META})
