"""Test the shared reference and all eight lateral failure patterns."""

from pathlib import Path
import itertools
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import steering_comparison as sc


class TestSteeringComparison(unittest.TestCase):
    def test_masks(self):
        names = ("native", "encoder", "assist")
        cases = {}
        for i, flags in enumerate(itertools.product([True, False], repeat=3)):
            x = {}
            for name, fails in zip(names, flags):
                x[name] = dict(
                    kind="nl",
                    phase="fog",
                    street=str(i),
                    fog="S40",
                    v=[10.0] + [5.0] * 90,
                    outcome="off_route" if fails else "timeout",
                )
            cases[(str(i), "nl", "S40", "A")] = x
        report = sc.describe(cases, names)
        self.assertEqual(report["encoder_recoveries"], 2)
        self.assertEqual(report["also_recovered_by_assistance"], 1)
        self.assertEqual(set(report["lateral_failures"].values()), {1})
        self.assertEqual(len(report["lateral_failures"]), 8)
        for name in names:
            self.assertEqual(report["totals"][name]["lateral"], 4)
        del x["native"]
        with self.assertRaises(ValueError):
            sc.describe(cases, names)

    def test_alignment(self):
        arc = list(sc.records.runs())
        controls = [
            t
            for t in sc.cohort.read()
            if t["policy"] == "ltf" and t["phase"] == "fog" and t["arm"] == "g8"
        ]

        def cases():
            return sc.reference(arc, "ltf", False)

        self.assertEqual(len(controls), 33)
        extra = [dict(t, arm="turn") for t in controls]
        for primary, secondary in (
            (controls[:-1], extra),
            (controls, extra[1:]),
            (controls, extra + extra[:1]),
            (controls + controls[:1], extra),
            (controls, [dict(extra[0], seed="K")] + extra[1:]),
            ([dict(controls[0], v=[9.0] + controls[0]["v"][1:])] + controls[1:], extra),
        ):
            with self.assertRaises(ValueError):
                sc.add_steering(cases(), primary, secondary)
        data = cases()
        sc.add_steering(data, controls, extra)
        out = sc.describe(data, ("native", "encoder", "assist"))
        self.assertEqual(out["totals"]["native"], out["totals"]["assist"])
        self.assertEqual(out["also_recovered_by_assistance"], 0)
        self.assertEqual(out["encoder_recoveries"], 22)
        repeat = next(
            t
            for t in arc
            if t.suite == "transfer_panda"
            and t.policy == "ltf"
            and t.kind == "nl"
            and t.arm == "distilled_layer"
        )
        with self.assertRaises(ValueError):
            sc.reference(arc + [repeat], "ltf", False)
        with self.assertRaises(ValueError):
            sc.reference([t for t in arc if t.id != repeat.id], "ltf", False)


if __name__ == "__main__":
    unittest.main()
