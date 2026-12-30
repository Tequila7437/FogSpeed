import unittest
import numpy as np
from fogspeed import driver_margin as dm


class UniqueTest(unittest.TestCase):
    def test_positions(self):
        mask = np.array([[True, False, False], [False, True, True]])
        hit = np.array([[True, False, False], [True, False, True]])
        val = dm.count(mask, hit)
        self.assertEqual(val["total"], 6)
        self.assertEqual(val["overlap"], 2)
        self.assertEqual(val["next"], 1)
        self.assertEqual(val["platoons"], dict(total=2, short=2, first=2, overlap=2))
        with self.assertRaises(ValueError):
            dm.count(mask, hit[1])
