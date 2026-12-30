"""Use the same sampled drivers for all roads."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import driver_draws as d


class PairedTest(unittest.TestCase):
    def test_drivers(self):
        for source, n in [("nuScenes", 10), ("PandaSet", 11)]:
            y = np.ones((n, 200)) * 0.6
            np.testing.assert_allclose(d.contrast(y, source, 200)["ci"], [0.6, 0.6])
            y[:, ::2] = -0.6
            a = d.contrast(y, source, 1000)
            self.assertEqual((a["gain"], a["loss"]), (100, 100))
            self.assertAlmostEqual(a["change"], 0)
            w = np.random.default_rng(2026122924).integers(0, 200, size=(1000, 200))
            q = np.mean(y[0][w], axis=1)
            np.testing.assert_allclose(np.percentile(q, [2.5, 97.5]), a["ci"])
            self.assertRaises(ValueError, d.contrast, y[:, :199], source)


if __name__ == "__main__":
    unittest.main()
