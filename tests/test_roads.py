"""Known overlaps and the weighting of unequal road groups."""

import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import roads
from fogspeed import cohort as c


class TestRoads(unittest.TestCase):
    def test_connected(self):
        for rule, n, p in (("scene", 10, 11), ("road", 9, 11), ("log", 6, 11), ("session", 6, 2)):
            self.assertEqual(list(map(len, roads.units(c.NUSCENES + c.PANDASET, rule))), [n, p])
        subset = ("scene-0167", "scene-0254")
        self.assertEqual(len(roads.units(subset, "log")[0]), 1)
        self.assertEqual(len(roads.units(subset, "road")[0]), 2)
        self.assertRaises(ValueError, roads.units, ["unknown"], "log")
        self.assertRaises(ValueError, roads.sensitivity, {"scene-0051": np.nan})

    def test_weights(self):
        names = ("scene-0166", "scene-0167", "scene-0254", "scene-0051")
        w, blocks = roads.draw_sums(names, "log", 500)
        self.assertEqual(len(blocks), 2)
        self.assertTrue(np.all(w[:, 0] == w[:, 1]) and np.all(w[:, 1] == w[:, 2]))
        self.assertEqual(set(w.sum(1)), {2, 4, 6})
        z = roads.sensitivity(dict(zip(names, [0.0, 0.0, 0.0, 1.0])), draws=500)
        self.assertEqual(z["change"], 0.25)
        self.assertEqual(z["ci"], [0.0, 1.0])
        self.assertEqual(z["higher"], 1)
        self.assertEqual(roads.sensitivity(dict.fromkeys(c.NUSCENES, -1.0))["p"], 2.0 / 64.0)

    def test_two_datasets(self):
        a = dict.fromkeys(c.NUSCENES, 0.0)
        a.update(dict.fromkeys(c.PANDASET, 1.0))
        for rule in ("scene", "road", "log", "session"):
            v = roads.sensitivity(a, rule, 300)
            np.testing.assert_allclose(v["ci"], [11 / 21, 11 / 21])
            self.assertAlmostEqual(v["without_overlap"], 11 / 19)


if __name__ == "__main__":
    unittest.main()
