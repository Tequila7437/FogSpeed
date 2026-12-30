"""Known tails, speed limits, assignment weights and clustered contrasts."""

from itertools import product
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import budget as b


class Tests(unittest.TestCase):
    def test_shortfall(self):
        v = 5.0
        d = math.exp(0.17) * v + v * v / 6.8
        self.assertAlmostEqual(b.conditional(v, d), 0.5)
        self.assertEqual(b.conditional(v, 1), 1.0)
        self.assertEqual(b.conditional(0.0, 100.0), 0.0)
        self.assertEqual(b.shortfall(0.0, 20.0), 0.0)
        with self.assertRaises(ValueError):
            b.limit(10, 0)
        with self.assertRaises(ValueError):
            b.limit(-10, 1)
        for vis in (10, 20, 40):
            one, all_ten = b.limit(vis, 1), b.limit(vis, 10)
            self.assertTrue(0 < all_ten < one <= 10.0)
            for n, v in ((1, one), (10, all_ten)):
                self.assertLessEqual(b.shortfall(v, vis), 0.05 / n)
                self.assertGreater(b.shortfall(v + 1e-7, vis), 0.05 / n)

    def test_signs(self):
        for data, rule, p in (
            ("nuScenes", "log", 2 / 64),
            ("PandaSet", "scene", 2 / 2048),
            ("PandaSet", "session", 0.5),
        ):
            d = {s: 0.25 for s in b.STREETS[data]}
            self.assertEqual(b.permutation(d, rule), p)
            self.assertEqual(b.permutation({k: 0 for k in d}, rule), 1.0)

    def test_controlled(self):
        def case(n):
            return dict(
                no_contact=n, all_free=n, contact=[200 - n] + [0] * 9, conflict=[200 - n] + [0] * 9
            )

        for source in b.STREETS:
            rows = []
            for s, f in product(b.STREETS[source], b.FOG[source]):
                for tag in "HJ" if source == "nuScenes" else "K" if f.startswith("L") else "A":
                    r = dict(source=source, policy="test", street=s, fog=f, seed=tag, arm="g8", kind="st")
                    if s != b.STREETS[source][0]:
                        r["profiles"] = {
                            k: case(150 if k == f.strip("LSF") else 50)
                            for k in ("reference", "single", "10", "20", "40")
                        }
                    rows.append(r)
            with patch.object(
                b, "population", return_value=({"v0": np.full((200, 10), 10.0)}, None, None, None)
            ):
                stats = b.report(rows, source, ["test"], draws=100)["test"]
                self.assertAlmostEqual(
                    stats["platoon"]["contact_free"],
                    0.75 * (len(b.STREETS[source]) - 1) / len(b.STREETS[source]),
                )
                self.assertAlmostEqual(stats["platoon"]["contact"], 0.025)
                self.assertGreater(stats["platoon"]["contact_free"], stats["shuffled"]["contact_free"])
                self.assertAlmostEqual(stats["platoon"]["desired"], stats["shuffled"]["desired"])
                self.assertRaises(ValueError, b.summary, rows[:-1], source)


if __name__ == "__main__":
    unittest.main()
