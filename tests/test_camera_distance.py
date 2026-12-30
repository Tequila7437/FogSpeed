"""Equal speed caps for missing and observed camera inputs."""

import unittest
import numpy as np
from fogspeed import camera_distance as d


class MatchedTests(unittest.TestCase):
    def check(self, value):
        p = dict(v0=np.array([1.5, 8.0, 10.0]))
        q = dict(frame=0, fog="LF10", lin=[value, "" if value else "flat"])
        data = d.caps(p, 10, q)
        for target in data.values():
            self.assertEqual(target[0], 1.5)
            self.assertTrue(np.all(target <= p["v0"]))
        return data

    def test_unknown(self):
        c = self.check(None)
        np.testing.assert_array_equal(c["image"], c["same_fallback"])
        self.assertAlmostEqual(c["standard_image"][-1], 5.32, places=2)

    def test_observed(self):
        c = self.check(10.0)
        np.testing.assert_array_equal(c["standard_image"], c["standard_truth"])
        np.testing.assert_array_equal(c["standard_image"], c["same_fallback"])
        self.assertAlmostEqual(c["image"][-1], 1.96, places=2)
