import unittest

from fogspeed.road_mix import BANDS, blocks, summarize


def data(neg=0.5, pos=0.5):
    return [
        dict(
            recording=i,
            upper_m=band,
            bin=min(int(p * 10), 9),
            frames=n,
            probability_sum=n * p,
            detections=n * int(p > 0.5),
        )
        for i in range(3)
        for n, band in zip((1, 10, 2, 3, 4), BANDS)
        for p in [pos if band else neg]
    ]


class RoadMix(unittest.TestCase):
    def test_pool_before_absolute_value(self):
        same = summarize(data(), repeats=100)
        self.assertEqual(same["frames"], 60)
        self.assertEqual(same["ece"]["value"], 0)
        self.assertEqual(same["underestimate"]["value"], 0)
        self.assertEqual(same["recall"]["value"], 0)
        exact = summarize(data(0, 1), repeats=80)
        self.assertEqual(exact["ece"]["ci"], [0, 0])
        self.assertEqual(exact["recall"]["value"], 1)

    def test_weighting_and_sign(self):
        bad = summarize(data(0.9, 0.3), repeats=80)
        self.assertAlmostEqual(bad["ece"]["value"], 0.8)
        self.assertAlmostEqual(bad["underestimate"]["value"], -0.1)
        self.assertEqual(bad["skipped"], 0)
        self.assertAlmostEqual(bad["ece"]["leave_one"][1], 0.8)
        rows = data(0.1, 0.9)
        for r in rows:
            if r["upper_m"] == 20:
                r["detections"] = 0
        self.assertEqual(summarize(rows, repeats=80)["recall"]["value"], 0.75)

    def test_validation(self):
        with self.assertRaises(ValueError):
            blocks(data() + data())
        with self.assertRaises(ValueError):
            summarize([r for r in data() if r["upper_m"] != 60])
        with self.assertRaises(ValueError):
            blocks([dict(data()[0], bin=8)])
