"""Invariance and fallback behavior for visibility-based advice."""

import unittest
from fogspeed import camera_advice as c


class TestFrameAdvice(unittest.TestCase):
    def test_missing_is_prespecified(self):
        case = dict(frame=0, fog="LF10", lin=[None, "flat"], enc=[10.0, ""])
        self.assertEqual(c.advice(case, "linear"), c.a.budget.limit(20.0, 10))
        self.assertIsNone(c.advice(case, "linear_skip"))
        self.assertIsNone(c.advice(case, "matched_skip"))

    def test_estimate_not_true_input(self):
        q = dict(frame=0, fog="S10", lin=[17.5, ""], enc=[10.4, ""])
        cap = c.a.budget.limit(17.5, 10)
        self.assertEqual(c.advice(q, "linear"), cap)
        self.assertEqual(c.advice(dict(q, fog="LF40"), "linear"), cap)
        self.assertEqual(c.advice(q, "matched"), c.a.budget.limit(10.4, 10))
        self.assertEqual(c.advice(q, "linear_skip"), cap)
        with self.assertRaises(ValueError):
            c.advice(dict(q, frame=10), "linear")
        with self.assertRaises(ValueError):
            c.advice(q, "invalid")

    def test_keep_failed_case(self):
        q = dict(frame=0, policy="sample", street="x", fog="S10", seed="H")
        r = dict(q, report=7, outcome="off_route", signed=3.0, gap=10.0)
        out = c.replay(r, q)
        self.assertEqual(set(out), set(c.a.META))
        with self.assertRaises(ValueError):
            c.replay(r, dict(q, seed="J"))
