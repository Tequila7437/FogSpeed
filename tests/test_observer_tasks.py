"""Construct empty roads, late reports, early exits and paired stops."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import observer_tasks as o


class Observer(unittest.TestCase):
    def test_speed(self):
        a = dict(v=[4.0, 6.0, 6.0, 6.0, 5.9, 5.9], final_speed=5.0, report=1, report_gap=6.0)
        self.assertEqual(o.reaction(a), (0.0, -1.0))
        self.assertEqual(o.reaction(dict(a, report_gap=5.0, v=a["v"][:-1])), (-1.0, None))
        self.assertEqual(o.reaction(dict(a, final_speed=7.0)), (0.0, 1.0))
        self.assertEqual(o.reaction(dict(a, report=None)), (None, None))

    def test_interaction(self):
        trials = []
        for m in o.co.POLICIES:
            for phase in o.PHASES:
                for s, k, f, j, a in o.co.manifest(phase):
                    if a not in o.ARMS:
                        continue
                    r = dict(
                        policy=m,
                        phase=phase,
                        street=s,
                        kind=k,
                        fog=f,
                        seed=j,
                        arm=a,
                        outcome="timeout",
                        v=[2.0] * 110,
                        final_speed=3.0,
                    )
                    if k == "nl" and (a == "uncapped" or (a == "observer" and j == "J")):
                        r.update(outcome="off_route")
                    if k == "st":
                        ok = a != "uncapped"
                        r.update(
                            outcome="stopped" if ok else "collision_lead",
                            gap=3.0,
                            signed=2.0,
                            min_signed=1.0,
                            report=1,
                            report_gap=1.0,
                            first_free=150 if ok else 0,
                            first_hold=0,
                            all_free=0,
                        )
                    trials.append(r)
        z = o.analyze(trials[::-1], draws=30)
        self.assertEqual(len(z), 8)
        for m in o.co.POLICIES:
            left = z[m + "/observer"]
            self.assertEqual(left["contacts"]["hits"], 0)
            self.assertEqual(left["scores"]["joint"]["left"], 0.375)
            self.assertEqual(left["scores"]["joint"]["right"], 0.75)
            self.assertEqual(left["rates"][0]["clear"], 0.5)
            right = z[m + "/uncapped"]
            self.assertEqual(right["contacts"]["enough"], 80)
            self.assertEqual(right["contacts"]["adequate_half"], 80)
            self.assertEqual(right["contacts"]["adequate_slower"], 0)
            self.assertEqual(right["contacts"]["adequate_mean_acc"], 0.0)
            self.assertEqual(right["contacts"]["paired"], [80, 0, 0])
            self.assertEqual(right["scores"]["joint"]["ci"], [0.75, 0.75])
            self.assertEqual(right["rates"][0]["approach"], 0.0)
        for t in (trials[:-1], trials + [trials[-1]]):
            with self.assertRaises(ValueError):
                o.analyze(t, draws=10)


if __name__ == "__main__":
    unittest.main()
