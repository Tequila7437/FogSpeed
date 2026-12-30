"""Test impact multiplicities and interval signs."""

from pathlib import Path
import sys
from itertools import product
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import headstart as hs


class HistoryTest(unittest.TestCase):
    def test_counts(self):
        a = np.zeros((200, 10), bool)
        a[1, :] = True
        a[2, :2] = True
        a[3, 0] = True
        self.assertEqual(hs.histogram(a), [197, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1])
        with self.assertRaises(ValueError):
            hs.histogram(a[:, :9])

    def test_effect(self):
        allrows = []
        for s, f, z, a in product(hs.co.NUSCENES, hs.co.STOP, "HJ", hs.adv.ARMS):
            row = dict(policy="test", kind="st", street=s, fog=f, seed=z, arm=a)
            if z == "J":
                for mode in hs.CONDITIONS:
                    y = [0] * 11
                    y[5 if mode == "early5" else 10] = 200
                    if mode == "early2":
                        y = [200] + [0] * 10
                    row[mode] = dict(conflict=y, contact=[200] + [0] * 10)
            allrows.append(row)
        z = hs.summarize(allrows, 100)["late2"]
        self.assertEqual(z["matched"]["conflict"]["zero"], 0.0)
        self.assertEqual(z["early0_to_early2"]["ci"], [0.5, 0.5])
        self.assertEqual(z["early0_to_early5"]["conflict_fraction"]["change"], -0.5)
        self.assertEqual(z["early5"]["conflict"]["five_or_more"], 1.0)
        self.assertEqual(z["early5"]["contact"]["vehicles"], 0.0)


if __name__ == "__main__":
    unittest.main()
