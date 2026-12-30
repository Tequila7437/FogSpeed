"""Check recipient assignment, early exits, contact positions and joint denominators."""

from itertools import product
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import participation as a


class ParticipationTest(unittest.TestCase):
    def test_assignment(self):
        for batch in a.BATCHES:
            draws = [a.recipients(batch, k) for k in ("0", "2", "5", "8", "10")]
            for x, n in zip(draws, [0, 2, 5, 8, 10]):
                self.assertTrue((x.sum(1) == n).all())
            self.assertTrue(all((x <= y).all() for x, y in zip(draws, draws[1:])))
        self.assertFalse(np.array_equal(a.recipients(0, "5"), a.recipients(1, "5")))
        self.assertTrue(a.recipients(0, "front")[:, :5].all())
        self.assertTrue(a.recipients(0, "rear")[:, 5:].all())
        v = np.broadcast_to(np.arange(1.0, 11.0), (200, 10)).copy()
        with patch.object(a.ba.b, "limit", return_value=3.0):
            y = a.settings(dict(v0=v), 20, 0, "front")
            self.assertEqual(y["v0"][0].tolist(), [1, 2, 3, 3, 3, 6, 7, 8, 9, 10])
            self.assertEqual(v[0, 4], 5.0)
            with self.assertRaises(ValueError):
                a.settings(dict(v0=v), 20, 0, "6")

    def test_first(self):
        when = np.full((6, 10), np.nan)
        when[0, 0] = 1
        when[1, [3, 9]] = [5, 3]
        when[2, [0, 1]] = 2
        when[3, 1] = 15
        when[4, 5] = 1
        first = a.first_position(when)
        self.assertEqual(first.tolist(), [1, 10, 11, 2, 6, 0])
        reduced = np.zeros((6, 10), bool)
        reduced[1, 9] = True
        reduced[3, 0] = True
        reduced[4, [4, 5]] = True
        counts = a.adjacency(first, reduced)
        self.assertEqual(counts[1].tolist(), [0, 1, 1, 1])
        self.assertEqual(counts[0].sum(), 54)
        when[0, 0] = -1
        with self.assertRaises(ValueError):
            a.first_position(when)

    def test_joint(self):
        m = a.co.POLICIES[0]
        rows = []
        ref = {}

        def outcome(n):
            pos = np.zeros(200, dtype=np.uint8)
            pos[:n] = 7
            return dict(first=pos.tobytes().hex(), immediate=a.bt.encode(np.arange(200) < n // 2))

        for s, f, h in product(a.co.NUSCENES, a.co.STOP, "HJ"):
            key = (m, "st", s, f, h, "tight")
            item = dict(zip(a.ff.FIELDS, key))
            ref[key] = dict(item)
            item["batch"] = 0
            if h == "H":
                for mode, n in zip(a.LEVELS, [100, 80, 50, 20, 0, 80, 10]):
                    item[mode] = outcome(n)
                for mode, n in (("none", 100), ("ten", 0)):
                    ref[key][mode] = dict(
                        immediate=a.bt.encode(np.arange(200) < n // 2),
                        any_contact=a.bt.encode(np.arange(200) < n),
                    )
            rows.append(item)
        fp = dict(v0=np.full((200, 10), 10.0))
        with (
            patch.object(a, "population", return_value=(fp,)),
            patch.object(a.ba.b, "limit", return_value=3.0),
        ):
            d = a.summarize(rows, 0, [m], ref, draws=80)
        self.assertEqual(d["successful_stops"], 40)
        self.assertEqual(d["all"]["0"], [4000, 6000])
        self.assertEqual(d["all"]["5"], [6000, 7000])
        self.assertEqual(d["all"]["10"], [8000, 8000])
        self.assertEqual(d["fog"]["20"]["n"], 8000)
        self.assertAlmostEqual(d["effects"]["all"]["0_5"]["change"], 0.125)
        self.assertAlmostEqual(d["adjusted"]["0_5"], 0.0625)
        with self.assertRaises(ValueError):
            a.check(rows[:-1], 0, [m], ref)
        with self.assertRaises(ValueError):
            a.check(rows + [rows[-1]], 0, [m], ref)
        rows[0].pop("front")
        with self.assertRaises(ValueError):
            a.check(rows, 0, [m], ref)
        self.assertEqual(a.score(rows[1], "5").sum(), 0)
        bad = outcome(2)
        bad["first"] = "01" * 200
        with self.assertRaises(ValueError):
            a.decode(bad)

    def test_pair_direction(self):
        x = np.ones((10, 200))
        self.assertEqual(a.contrast(-x, 60)["ci"], [-1, -1])
        self.assertEqual(a.contrast(0 * x, 40)["p"], 1.0)
        with self.assertRaises(ValueError):
            a.contrast(x[:9], 10)


if __name__ == "__main__":
    unittest.main()
