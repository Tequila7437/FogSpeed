"""Test the endpoints, denominators and direction of comparisons."""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import common_window as w


class Window(unittest.TestCase):
    def test_lengths(self):
        def span(*ns):
            return w.trim([{"v": [10.0] * n} for n in ns])

        self.assertEqual(span(63, 130), 63)
        self.assertEqual(span(130, 130), 120)
        self.assertEqual(span(90, 70, 140, 67), 67)
        with self.assertRaises(ValueError):
            span(0, 110)
        with self.assertRaises(ValueError):
            w.simulate({"v": [10.0] * 5}, 6)

    def test_future(self):
        row = dict(fog="S20", v=[10.0] * 100, final_speed=8.0)
        a = w.simulate(row, 60)
        b = w.simulate(dict(row, v=[10.0] * 61 + [0.0] * 39, final_speed=0.0), 60)
        self.assertEqual(w.counts(a), w.counts(b))
        self.assertTrue((a["min_ttc"] == b["min_ttc"]).all())
        c = w.simulate(dict(row, v=[10.0] + [0.0] * 99, final_speed=0.0), 60)
        self.assertGreater(w.counts(c)["first"], w.counts(a)["first"])
        self.assertEqual(len(w.simulate(row, 17, 1)["traj"]), 34)

    def test_direction(self):
        def row(x):
            return dict(total=10 * x, first=x, contacts=0)

        groups = {
            "ltf": {
                s: dict(steps=37, orig=row(12), g8=row(4), path=row(3), turn=row(6)) for s in w.STREETS
            }
        }
        y = w.summarize(groups, "steering", draws=50)
        self.assertAlmostEqual(y["ltf/native"]["total"]["change"], -0.04)
        self.assertAlmostEqual(y["ltf/shared"]["first"]["change"], 0.015)
        self.assertAlmostEqual(y["ltf/shared"]["contacts"]["change"], 0.0)
        self.assertEqual(y["ltf/shared"]["median"], 3.7)
        groups["ltf"].pop(w.STREETS[0])
        with self.assertRaises(ValueError):
            w.summarize(groups, "steering", draws=5)


if __name__ == "__main__":
    unittest.main()
