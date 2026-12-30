"""Known traffic events, position order and matched denominators."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import following as ff


def sample(street, arm, fog, hits):
    obs = None if hits is None else dict(conflict=hits, contact=[0] * 10)
    return dict(street=street, arm=arm, fog=fog, seed="H", stop=obs)


class Traffic(unittest.TestCase):
    def test_thresholds(self):
        state = dict(
            conflict=np.zeros((200, 10), bool),
            impact=np.full((200, 10), np.inf),
            min_ttc=np.full((200, 10), 1.5),
            max_drac=np.full((200, 10), 3.4),
        )
        state["min_ttc"][0, 0] = 1.49
        state["max_drac"][0, 1] = 3.41
        state["impact"][1, 9] = 0.0
        state["conflict"][0, :2] = True
        state["conflict"][1, 9] = True
        d = ff.collapse(state)
        self.assertEqual(d, dict(conflict=[1, 1] + [0] * 7 + [1], contact=[0] * 9 + [1], all_free=198))
        state["conflict"][0, 1] = False
        self.assertRaises(ValueError, ff.collapse, state)

    def test_paired_denominator(self):
        streets = ff.co.NUSCENES[:2]
        rows = []
        for (s, v), a, b in zip(
            [(streets[0], "S10"), (streets[0], "S20"), (streets[1], "S10")],
            ([100] + [0] * 9, [60] + [0] * 9, None),
            ([0] + [40] * 9, [0] + [0] * 9, [40] + [20] * 9),
        ):
            rows.extend([sample(s, "orig", v, a), sample(s, "g8", v, b)])

        def measure(data):
            return ff.rates(data, streets, "stop", "orig", "g8", 400)

        q = measure(rows[::-1])
        self.assertEqual((q["all"], q["shared"], q["streets"]), (3, 2, 1))
        self.assertLess(q["nonempty_draws"], 400)
        self.assertAlmostEqual(q["conflict"]["change"][0], -0.4)
        self.assertAlmostEqual(q["conflict"]["change"][-1], 0.1)
        self.assertEqual(q["conflict"]["lower"][0], 1)
        self.assertEqual(q["conflict"]["higher"][1], 1)
        self.assertEqual(q["contact"]["higher"], [0] * 11)
        self.assertEqual(measure(rows[-2:]), {"shared": 0, "all": 1, "streets": 0})
        self.assertRaises(ValueError, measure, rows[:-1])
        self.assertRaises(ValueError, measure, rows + [rows[0]])


if __name__ == "__main__":
    unittest.main()
