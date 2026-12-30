"""Qualifying stops and the ordering of ten simulated followers."""

from unittest import TestCase
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visuals import follower_panel as fp


class Check(TestCase):
    def test_speed_difference(self):
        early = [[10.0, v] + [v] * 9 for v in [3.0, 6.0, 9.0]]
        late = [[10.0, v] + [v] * 9 for v in [9.0, 7.0, 8.0]]
        pairs = list(zip(early, late, strict=True))
        q = fp.difference_trace(pairs + [(early[0][:-1], late[0])], 1)
        self.assertNotEqual(q["v"][-1], fp.median(r[-1] for r in late) - fp.median(r[-1] for r in early))
        self.assertEqual(q, dict(v=[0.0] + [1.0] * 10, n=3, higher=2, lower=1))
        self.assertEqual(fp.difference_trace([(b, a) for a, b in pairs], 1)["v"][-1], -1.0)
        self.assertEqual(fp.difference_trace([(late[0], late[0])], 1)["lower"], 0)
        self.assertIsNone(fp.difference_trace(pairs, 2))
        self.assertIsNone(fp.difference_trace([], 1))
        self.assertRaises(ValueError, fp.difference_trace, [(early[0], [float("nan")] * 11)], 1)

    def test_pairs(self):
        positions, tests = [], []
        for arm in fp.following.ARMS:
            for s, f, q in fp.product(fp.co.NUSCENES, fp.co.STOP, "HJ"):
                info = dict(arm=arm, policy="ltf", kind="st", street=s, fog=f, seed=q)
                missing = (arm == "late2" and q == "J") or (arm == "late1" and f == "LF20")
                step = None if missing else dict(conflict=list(range(10)))
                positions.append(dict(**info, stop=step))
                if arm in fp.exposure.ARMS:
                    tests.append(dict(**info, **dict.fromkeys(fp.exposure.MODES, step)))
        get = lambda: fp.panel(positions, tests, ["ltf"])["LTF"]
        result = get()
        self.assertEqual(result[1]["LF20"]["pairs"], 0)
        self.assertEqual(result[1]["all"]["pairs"], 60)
        self.assertEqual(result[2]["all"]["pairs"], 40)
        self.assertEqual(result[3]["all"]["pairs"], 80)
        self.assertEqual(result[2]["S10"]["counts"]["immediate"][1][8], 80)
        self.assertEqual(result[2]["all"]["counts"]["continuous"][0][9], 360)
        self.assertNotIn("immediate", result[1]["all"]["counts"])
        tests[0]["continuous"] = None
        self.assertRaises(ValueError, get)
        positions.pop()
        self.assertRaises(ValueError, get)


if __name__ == "__main__":
    import unittest

    unittest.main()
