"""Test speed advice against known eligibility, link order and pairing."""

from itertools import permutations, product
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import advisory as a


def case(hits):
    return {"conflict": [hits, 0] + [0] * 8, "contact": [0] * 10, "all_free": 200 - hits}


class TestAdvice(unittest.TestCase):
    def test_participation(self):
        fp = dict(v0=np.broadcast_to(np.arange(1.0, 11.0)[::-1], (200, 10)), tau=np.full((200, 10), 1.0))
        for first in [True, False]:
            received = a.desired(fp, 3.0, first)
            self.assertEqual(received["v0"][0, 0], 3.0)
            self.assertEqual(received["v0"][0, 1], 9.0 if first else 3.0)
            self.assertEqual(received["v0"][0, -1], 1.0)
            self.assertIs(received["tau"], fp["tau"])
        self.assertEqual(fp["v0"][0, 0], 10.0)
        with self.assertRaises(ValueError):
            a.desired(fp, -1.0)

    def test_permutations(self):
        cells = [10, 20, 20, 40]
        scores = np.arange(12).reshape(4, 3) ** 2
        rows = [
            dict(
                fog=f"LF{v}",
                none=case(5),
                first=case(1),
                **dict(zip(("10", "20", "40"), map(case, score))),
            )
            for v, score in zip(cells, scores)
        ]
        values = a.totals(rows)
        brute = [
            sum(scores[i, a.VISIBILITY.index(z)] for i, z in enumerate(perm))
            for perm in permutations(cells)
        ]
        self.assertAlmostEqual(values["independent"]["all_free"], 1 - np.mean(brute) / 800)
        self.assertAlmostEqual(values["matched"]["all_free"], 1 - (0 + 16 + 49 + 121) / 800)
        self.assertAlmostEqual(values["matched"]["conflict"][1], 0.0)

    def test_signal_and_failed_stops(self):
        rows = []
        for street, fog, z, arm in product(a.co.NUSCENES, a.co.STOP, "HJ", a.ARMS):
            r = dict(street=street, fog=fog, seed=z, arm=arm, policy="test", none=None)
            if arm == "g8" and z == "H":
                r.update(none=case(200), first=case(50))
                for v in a.VISIBILITY:
                    r[str(v)] = case(0 if v == int(fog.strip("SLF")) else 200)
            rows.append(r)
        vals = a.report(rows, ["test"], draws=200)["test"]
        self.assertEqual(vals["g8"]["matched"]["all_free"], 0.5)
        self.assertAlmostEqual(vals["g8"]["independent"]["all_free"], 0.1875)
        s = vals["g8"]["independent_to_matched"]["log"]
        self.assertEqual(s["ci"], [0.3125, 0.3125])
        self.assertEqual(s["adjusted"], 2 / 64)
        self.assertEqual(vals["late2"]["none"]["all_free"], 0.0)
        self.assertIsNone(vals["late2"]["matched"]["conflict"])
        self.assertIsNone(vals["late2"]["first_to_matched"]["log"]["follower2"])
        with self.assertRaises(ValueError):
            a.summary(rows[:-1])
        with self.assertRaises(ValueError):
            a.vector(dict(case(3), all_free=199))


if __name__ == "__main__":
    unittest.main()
