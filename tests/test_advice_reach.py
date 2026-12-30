from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import advice_reach as a


class ReachTest(unittest.TestCase):
    def test_mix(self):
        x = dict(v0=np.full((200, 10), 9.0))
        x["v0"][0, :] = 1
        with patch.object(a.p.ba.b, "limit", return_value=3.0):
            for k in a.STEPS:
                y = a.change(x, 10, k)["v0"]
                self.assertEqual(y[1].tolist(), [3.0] * k + [9.0] * (10 - k))
                self.assertTrue((y[0] == 1).all())
                self.assertTrue((x["v0"][1:] == 9).all())

    def test_direction(self):
        template = dict(
            street="scene-0166", arm="tight", seed="H", kind="st", policy="ltf", batch=0, fog="S10"
        )

        def log(first):
            events = bytes(first + [0] * (200 - len(first)))
            return dict(first=events.hex(), immediate="00" * 25)

        obs = dict(template)
        obs.update({"4": log([0, 5, 6, 11]), "5": log([6, 6, 6, 11]), "6": log([7, 0, 7, 9])})
        other = {**template, "front": obs["5"], "10": log([])}
        out = a.summarize([(obs, other), (template, template)])
        self.assertEqual((out["drives"], out["stops"]), (2, 1))
        self.assertEqual(out["no_contact"], [197, 196, 197])
        self.assertEqual(out["sixth"], [1, 3, 0])
        self.assertEqual(out["boundary"], [1, 3, 2])
        self.assertEqual(out["transitions"][0][0][6], 1)
        self.assertEqual(out["transitions"][1][6][7], 2)
        self.assertEqual(out["transitions"][1][11][9], 1)
        with self.assertRaises(ValueError):
            a.summarize([(obs, template)])
        with self.assertRaises(ValueError):
            a.summarize([(obs, dict(other, front=obs["6"]))])
        with self.assertRaises(ValueError):
            a.summarize([(obs, dict(other, seed="J"))])


if __name__ == "__main__":
    unittest.main()
