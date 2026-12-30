"""Timing of the update and optimization of visibility-independent choices."""

import unittest
from types import SimpleNamespace
import numpy as np
from fogspeed import provisional_limits as m


class TestProvisionalLimits(unittest.TestCase):
    def test_update_both_directions(self):
        law = SimpleNamespace(a_free=lambda v, x: x, a_idm=lambda gap, v, d, x, p: x)
        for first in (1.0, 4.0):
            rule = m.early.Update(law, 1, first, 2.0)
            for expected in (first, 2.0, 2.0):
                self.assertEqual(rule.a_free(0.0, 8.0), expected)
                self.assertEqual(rule.a_idm(4.0, 0.0, 0.0, 8.0, {}), expected)
        self.assertEqual(len(m.CANDIDATES), 29)
        self.assertEqual(len(set(m.CANDIDATES)), 29)
        self.assertNotIn("ten", m.CANDIDATES)

    def test_two_applicable_limits(self):
        options = np.array([[4.0, 92.0], [8.0, 60.0], [6.0, 80.0]])
        z = m.optimum(options, options[None], ["lower", "higher"], 0)
        self.assertEqual(z["weights"], {"lower": 0.5, "higher": 0.5})
        self.assertEqual(z["difference"], 4.0)
        self.assertEqual(z["interval"], [4.0, 4.0])
        h = m.optimum(options, None, ["lower", "higher"], 1)
        self.assertEqual(h["meters"], 5.5)
        self.assertEqual(h["difference"], 0.5)
        self.assertIsNone(m.optimum(options, None, ["lower"], 0))

    def test_qualifying_only_for_travel(self):
        values = np.zeros((200, 30, 2))
        values[:, :, 0] = 7.0
        values[1:, :, 1] = 1
        raw = np.full(30, 3.0)
        record = dict(street="segment")
        result = m.contrast([(record, (values, raw)), (record, None)])
        self.assertEqual(result["pairs"], 400)
        self.assertEqual(result["replays"], 200)
        self.assertEqual(result["values"]["wait"]["successes"], 199)
        self.assertEqual(result["values"]["ten"]["meters"], 7.0)
        self.assertEqual(result["values"]["ten"]["four"], 3.0)
        self.assertEqual(result["all"]["difference"], 0.0)
        self.assertEqual(m.contrast([(record, None)]), dict(pairs=200, replays=0))


if __name__ == "__main__":
    unittest.main()
