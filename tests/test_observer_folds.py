"""Check weather grouping, selection, ties, trigger thresholds and calibration."""

import unittest
from fogspeed import observer_folds as f


class RecordingTests(unittest.TestCase):
    def test_ranking(self):
        self.assertEqual(f.concordance([(0, 1), (0, 0), (1, 1), (-1, 0)]), [7, 8])
        with self.assertRaises(ValueError):
            f.concordance([(0, 1)])
        counts = {
            "dense": dict(original=[450, 600], tuned=[300, 600]),
            "light": dict(original=[2, 4], tuned=[3, 4]),
        }
        self.assertEqual(f.choose(counts), ("original", 0))
        counts["light"]["tuned"] = [4, 4]
        self.assertEqual(f.choose(counts), ("tuned", -0.125))

    def test_cutoffs(self):
        group = f.assess([(0.0, 0.0, 1), (1.0, 0.5, 1), (1.0, 0.6, 0), (1.0, -1.0, 0)])
        self.assertEqual((group["hit"], group["false_alarm"]), (1, 1))
        self.assertEqual(group["bins"][5], [1, 1, 0.5])
        with self.assertRaises(ValueError):
            f.assess([(0.0, 0.0, 0), (float("inf"), 0.0, 1)])

    def test_whole_recording(self):
        data = [
            dict(rec=k, weather=w, y=y, original=(k * (2 * y - 1), 0.0), tuned=(-k * (2 * y - 1), 0.0))
            for k in (-1, 1)
            for w in f.WEATHER
            for y in (0, 1)
        ]
        x = f.leave_out(data)
        self.assertEqual(x["folds"][0]["selected"], "original")
        self.assertEqual(x["folds"][1]["selected"], "tuned")
        y = f.summary(x)
        self.assertEqual(y["recordings"], 2)
        self.assertEqual(y["frames"], 12)
        for w in f.WEATHER:
            self.assertEqual(y["by_weather"][w]["selected"]["auroc"], 0)
        x["folds"][0]["selected"] = "tuned"
        with self.assertRaises(ValueError):
            f.summary(x)

    def test_tie_preference(self):
        data = [
            dict(rec=k, weather=w, y=y, original=(0.0, -1.0), tuned=(0.0, -1.0))
            for k in range(3)
            for w in f.WEATHER
            for y in (0, 1)
        ]
        x = f.leave_out(data)
        self.assertEqual(f.summary(x)["selected"], {"original": 3})
        for w in f.WEATHER:
            self.assertEqual(f.summary(x)["by_weather"][w]["selected"]["ece"], 0)
        x["scores"]["light"]["selected"]["bins"][5][1] = 5
        with self.assertRaises(ValueError):
            f.summary(x)


if __name__ == "__main__":
    unittest.main()
