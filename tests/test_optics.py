"""Analytical and recorded tests for the optional numerical dependencies."""

import importlib.util
import math
import unittest

from fogspeed.sight import estimate, fits

SCIENCE = all(importlib.util.find_spec(pkg) is not None for pkg in ("numpy", "scipy"))
RENDER = SCIENCE and importlib.util.find_spec("PIL") is not None


@unittest.skipUnless(SCIENCE, "Install requirements/render.txt")
class SightTests(unittest.TestCase):
    def test_recover_known_half_point(self):
        for half in (0.02, 0.12):
            transmission = [0.001, 0.01, 0.02, 0.04, 0.09, 0.12, 0.2, 0.3, 0.6]
            rate = [0.83 / (1 + (half / t) ** 3.5) for t in transmission]
            fit = estimate(transmission, rate, 0.83)
            self.assertAlmostEqual(fit.half, half, places=7)
            self.assertAlmostEqual(fit.slope, 3.5, places=6)
            self.assertAlmostEqual(fit.predict(half), 0.415, places=7)
            self.assertAlmostEqual(fit.relative_distance, -math.log(half, 50), places=7)

    def test_measured_distances(self):
        actual = fits()
        for channel, expected in [
            ("answers", (1.01, 0.55)),
            ("text", (0.96, 0.51)),
            ("tracks", (0.52, 0.31)),
        ]:
            pair = [actual[channel, fog] for fog in ("conventional", "calibrated")]
            self.assertEqual(tuple(round(f.relative_distance, 2) for f in pair), expected)


@unittest.skipUnless(RENDER, "Install requirements/render.txt")
class RenderTests(unittest.TestCase):
    def setUp(self):
        import numpy as np

        self.rgb = np.full((32, 320, 3), 32, np.uint8)
        self.depth = np.tile(np.linspace(0.1, 40.0, 320), (32, 1))

    def test_atmospheric_light(self):
        import numpy as np
        from fogspeed.render import render

        fog = render(self.rgb, self.depth, 20, calibrated=False, jpeg=0)
        t = np.exp(-3.912 * self.depth[..., None] / 20.0)
        expected = 32 * t + np.array([0.81, 0.8, 0.83]) * 255 * (1 - t)
        np.testing.assert_array_equal(fog, expected.astype(np.uint8))
        self.assertTrue((fog[0, -1] > fog[0, 0]).all())

    def test_sky_and_missing_depth(self):
        import numpy as np
        from fogspeed.render import render

        mask = np.full(self.depth.shape, 10)
        sky = render(self.rgb, self.depth, 40, semantic=mask, seed=16)
        for far in (0, -1, 400, np.nan, np.inf):
            rgb = render(self.rgb, np.full_like(self.depth, far), 40, seed=16)
            np.testing.assert_array_equal(sky, rgb)

    def test_noise_keys(self):
        import numpy as np
        from fogspeed.render import render

        def make(**kwargs):
            return render(self.rgb, self.depth, 20, **kwargs)

        base = make()
        np.testing.assert_array_equal(make(), base)
        for param in ("seed", "step", "camera"):
            self.assertFalse(np.array_equal(base, make(**{param: 1})))
        with self.assertRaises(ValueError):
            render(self.rgb, self.depth[:, :-1], 40)
        with self.assertRaises(ValueError):
            render(self.rgb, self.depth, 0)


if __name__ == "__main__":
    unittest.main()
