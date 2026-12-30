"""Controlled road profiles and failure handling for image-based visibility."""

import unittest
import numpy as np
from fogspeed import road_profile as m


class TestRoadProfile(unittest.TestCase):
    def test_unquantized_profile(self):
        for v in (10.0, 20.0, 40.0):
            h = np.maximum(np.arange(450) - m.HORIZON, 0.01)
            light = 0.8 - 0.65 * np.exp(-3.912 * m.RANGE_FACTOR / (v * h))
            sigma = 5.0
            for _ in range(3):
                d, cause = m.inflection(light, sigma)
                self.assertEqual(cause, "")
                sigma = np.clip(0.15 * d, 3.0, 15.0)
            self.assertLess(abs(3.912 * m.RANGE_FACTOR / (2.0 * d * v) - 1), 0.005)

    def test_quantized_profile_against_reference(self):
        # Constant color across a row preserves the effect of quantization.
        reference = {
            10.0: (10.35998733, 10.84226187),
            20.0: (20.47378238, 19.25724859),
            40.0: (39.62238118, 37.65483912),
        }
        for v in (10.0, 20.0, 40.0):
            u = np.arange(450) - m.HORIZON
            l = 0.8 - 0.65 * np.exp(-3.912 * m.RANGE_FACTOR / (v * np.maximum(0.01, u)))
            for raw in (True, False):
                encoded = l if raw else 1.055 * l ** (1.0 / 2.4) - 0.055
                pixel = np.broadcast_to(np.rint(255 * encoded[:, None, None]), (450, 800, 3))
                observed, error = m.estimate(pixel.astype(np.uint8), linear=not raw)
                self.assertEqual(error, "")
                self.assertAlmostEqual(observed, reference[v][0 if raw else 1], places=5)

    def test_blank_and_shape(self):
        rgb = np.full((450, 800, 3), 70, dtype=np.uint8)
        self.assertIsNone(m.estimate(rgb)[0])
        with self.assertRaises(ValueError):
            m.estimate(rgb[1:])
        with self.assertRaises(ValueError):
            m.estimate(rgb / 255.0)
