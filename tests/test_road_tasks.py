"""Known outcomes for matching by condition and pairing order."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import road_tasks as t


class Conditions(unittest.TestCase):
    def test_pairs(self):
        a, b = t.within([[1, 0], [1, 0]], [[0.1, 0.9], [0.9, 0.1]]), t.within([[1], [0]], [[0.2], [0.8]])
        self.assertEqual(a, (0.25, 0.25, -0.4, 0.4))
        self.assertEqual(b, (0.2, 0, -0.2, -0.2))
        x = t.within([[0, 0], [1, 1]], [[0.5, 0.6], [0.9, 0.3]])
        self.assertAlmostEqual(x[1], 0.6)
        self.assertEqual(x[2], x[3])
        for z in ([[0.8, 0.3], [1, 1]], [[1], [1, 0]], [[0], [1]], [[1, 1, 1], [1, 1, 0]]):
            with self.assertRaises(ValueError):
                t.within(z, [[1, 1], [1, 1]])

    def test_sites(self):
        data = []
        for p in t.co.POLICIES:
            for key in t.co.manifest("cross"):
                s, k, f, g, a = key
                r = dict(
                    policy=p,
                    phase="cross",
                    street=s,
                    kind=k,
                    fog=f,
                    seed=g,
                    arm=a,
                    outcome="timeout",
                    v=[2.0] * 110,
                    final_speed=3.0,
                )
                if k == "nl" and a == "orig":
                    r.update(outcome="off_route")
                if k == "st":
                    ok = a == "g8"
                    r.update(
                        outcome="stopped" if ok else "collision_lead",
                        gap=3.0,
                        signed=2.0,
                        min_signed=1.0,
                        report=None,
                        report_gap=None,
                        first_free=150 if ok else 0,
                        first_hold=0,
                        all_free=0,
                    )
                data.append(r)
        x = t.compare(data[::-1], "nuScenes", draws=50)
        self.assertEqual(x["drivor/native"]["joint"]["change"], 0.75)
        self.assertEqual(x["uniad/native"]["joint"]["ci"], [0.75, 0.75])
        self.assertEqual(x["ltf/native"]["front"]["right"], 1.0)
        z = t.transitions(data, "nuScenes")["alpamayo"]
        self.assertEqual((z["hit_to_front"], z["hit_to_joint"], z["lost"]), (80, 12000, 0))
        with self.assertRaises(ValueError):
            t.compare(data[:-1], "nuScenes", draws=20)
        with self.assertRaises(ValueError):
            t.compare(data + [data[-1]], "nuScenes", draws=20)


if __name__ == "__main__":
    unittest.main()
