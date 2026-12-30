import unittest
from types import SimpleNamespace
import numpy as np

from fogspeed import early_estimate as e


class TestEarlyEstimate(unittest.TestCase):
    def test_schedule(self):
        law = SimpleNamespace(a_free=lambda v, w: w, a_idm=lambda g, v, d, w, c: w)
        for step, expected in [(None, [3, 3, 3]), (0, [1, 1, 1]), (1, [3, 1, 1]), (2, [3, 3, 1])]:
            u = e.Update(law, step, 3, 1)
            for value in expected:
                self.assertEqual(u.a_free(0, 9), value)
                self.assertEqual(u.a_idm(1, 0, 0, 9, {}), value)
            self.assertEqual(u.tick, 3)
            self.assertRaises(RuntimeError, u.a_idm, 1, 2, 3, 4, 5)

    def test_direction(self):
        pref = {"v0": np.array([0.3, 8.0])}
        for code, sign in [("high", 1), ("higher", 1), ("low", -1)]:
            left, right = e.caps(pref, 10, code + "_update")
            self.assertEqual(np.sign(left[1] - right[1]), sign)
            self.assertEqual(left[0], right[0])
            self.assertEqual(left[0], 0.3)
            np.testing.assert_array_equal(left, e.caps(pref, 10, code)[1])
            np.testing.assert_array_equal(right, e.caps(pref, 10, "wait")[1])
        self.assertRaises(ValueError, e.caps, pref, 20, "invalid")

    def test_replay_count(self):
        def outcome(ids):
            x = np.zeros(200, bool)
            x[ids] = True
            mask = e.encode(x)
            return dict(hit=mask, first=mask, by_report=mask, meters=32.0)

        r = {name: outcome([0, 1]) for name in e.OPTIONS}
        r["wait"] = outcome([0, 3, 4])
        r["report"] = 24
        z = e.count([r, {}])
        self.assertEqual((z["pairs"], z["replays"]), (400, 200))
        self.assertEqual((z["start"]["gained"], z["start"]["lost"]), (2, 1))
        self.assertEqual(z["start"]["change"], 0.25)
        self.assertEqual(z["start"]["meters"], 32.0)
        self.assertIsNone(e.count([{}])["start"]["meters"])
