import csv
import gzip
import json
import math
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from fogspeed.attribution import contrasts, decompose, read_csv, swap_effects
from fogspeed.check import replay
from fogspeed.control import SafetyLayer, braking_distance, safe_speed, slowdown, target_speed
from fogspeed.metrics import calibration, events, excessive, sign_test, tally
from fogspeed.records import Run, chamber, runs
from fogspeed.report import examples, select


def sample(**kw):
    return replace(
        Run(
            "0001",
            "held",
            "alpamayo",
            "a",
            "nl",
            "S20",
            "H",
            "original",
            "timeout",
            True,
            0.1,
            None,
            (5.0,) * 120,
        ),
        **kw,
    )


class AnalyticTests(unittest.TestCase):
    def test_quadratic(self):
        for visibility in (10, 20, 40):
            v = safe_speed(visibility)
            self.assertAlmostEqual(0.5 * v + braking_distance(v) + 1.5, 0.66 * 0.766 * visibility)
            v = target_speed(visibility)
            self.assertAlmostEqual(0.6 * v + braking_distance(v) + 2.0, 0.49 * 0.766 * visibility)
            self.assertLess(v, safe_speed(visibility))
        self.assertEqual(1, slowdown(40))
        self.assertEqual(3, slowdown(10, 22))
        self.assertEqual(0, target_speed(4))
        for invalid in (-2, 0, float("nan"), math.inf):
            with self.assertRaises(ValueError):
                target_speed(invalid)

    def test_two_questions_brake_and_release(self):
        law = SafetyLayer(20)
        self.assertAlmostEqual(law.step(0.0, 10).speed, 9.3)
        self.assertFalse(law.step(0.1, 10, 3, 0.5001).braking)
        self.assertFalse(law.step(0.2, 10, 0, 0).braking)
        trigger = law.step(0.3, 10, 1, 0.5)
        self.assertTrue(trigger.onset)
        self.assertAlmostEqual(trigger.speed, 8.8)
        self.assertTrue(law.step(2.2, 4).braking)
        self.assertFalse(law.step(2.3, 2.3).braking)
        self.assertTrue(law.step(2.4, 2.2, 1, 0).braking)
        self.assertTrue(law.step(4.4, 2.299).braking)
        self.assertTrue(law.step(4.5, 0.49).latched)
        self.assertEqual(0, law.step(8, 0).speed)
        with self.assertRaises(ValueError):
            law.step(7, 0)
        with self.assertRaises(ValueError):
            law.step(9, 0, 1)

    def test_boundaries(self):
        self.assertIsNone(excessive(sample(speed=(8,) * 40)))
        self.assertTrue(excessive(sample(speed=(5.85,) * 41)))
        self.assertFalse(excessive(sample(speed=(5.83,) * 41)))
        late = sample(speed=(2.0,) * 81 + (10.0,) * 39)
        self.assertFalse(excessive(late))
        self.assertTrue(excessive(late, second=True))
        self.assertFalse(events(sample(speed=(0.5,)))["stop"])
        self.assertTrue(events(sample(speed=(0.499,)))["stop"])
        self.assertNotIn("fast", events(sample(fog="clear")))
        self.assertTrue(events(sample(outcome="off_route"))["lateral"])
        self.assertFalse(events(sample(street="scene-0411")))
        self.assertNotIn("stop", events(sample(street="scene-0411"), transfer=True))
        self.assertFalse(events(sample(kind="st", path_ok=False)))

    def test_direction_and_cluster(self):
        hit = [
            sample(kind="st", street=str(i), seed=str(j), outcome="collision_lead")
            for i in range(7)
            for j in range(2)
        ]
        clear = [replace(r, outcome="stopped") for r in hit]
        self.assertEqual((7, 0, 0.015625), sign_test(hit, clear, "collision"))
        self.assertEqual((0, 7, 0.015625), sign_test(clear, hit, "collision"))
        self.assertEqual((0, 0, 1), sign_test(hit, hit, "collision"))
        with self.assertRaises(ValueError):
            sign_test(hit, clear[:-1], "collision")
        self.assertEqual(swap_effects(0, 1, 2, 5), (5, 2, 3))
        self.assertEqual(calibration([{"a": 1.25}, {"a": 0.8}], "a")[1:], (2, 2))

    def test_trace_rejection(self):
        with TemporaryDirectory() as name:
            p = Path(name)
            with (p / "runs.csv").open("w") as f:
                csv.writer(f).writerows([["id", "samples"], ["0001", 3]])
            with gzip.open(p / "series.jsonl.gz", "wt") as f:
                json.dump({"id": "0009", "v": [1, 2, 3]}, f)
            with self.assertRaisesRegex(ValueError, "misaligned"):
                list(runs(p))


class RecordedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = list(runs())

    def test_coverage(self):
        self.assertEqual(len(self.data), 4058)
        self.assertEqual(
            Counter(r.policy for r in self.data), {"alpamayo": 2720, "uniad": 658, "ltf": 680}
        )
        self.assertEqual(len({r.street for r in self.data}), 21)
        self.assertEqual(sum(len(r.speed) for r in self.data), 447540)
        self.assertEqual(len({(r.suite, r.policy, r.arm, r.pair) for r in self.data}), 4058)

    def test_calibration(self):
        data = chamber()
        self.assertEqual(len({r["observer"] for r in data}), 7)
        for arm, pct, hits in (
            ("conventional", 55, 3),
            ("calibrated", 27, 8),
            ("lighting_specific", 10, 14),
        ):
            e, m, n = calibration(data, arm)
            self.assertEqual((round(100 * e), m, n), (pct, hits, 17))

    def test_confirmation(self):
        expected = {
            "original": (44, 30, 11, 26),
            "dehaze": (42, 28, 11, 28),
            "depth": (56, 17, 9, 22),
            "cap": (85, 0, 0, 5),
            "constant": (0, 72, 33, 18),
            "both": (5, 0, 10, 85),
            "layer": (0, 0, 16, 90),
        }
        for arm, values in expected.items():
            counts = tally(select(self.data, suite="confirmation", arm=arm))
            self.assertEqual(
                tuple(counts[k][0] for k in ("stop", "fast", "lateral"))
                + (90 - counts["speed_failure"][0],),
                values,
            )
            self.assertEqual(counts["speed_failure"][1], 90)

    def test_held(self):
        expected = {
            "original": (55, 25, 13, 25),
            "observer": (58, 24, 12, 11),
            "both": (4, 0, 19, 11),
            "uncapped": (4, 0, 26, 0),
            "layer": (1, 0, 24, 0),
        }
        for arm, values in expected.items():
            counts = tally(select(self.data, suite="held", arm=arm))
            self.assertEqual(
                [counts[k] for k in ("stop", "fast", "lateral", "collision")],
                list(zip(values, (90, 90, 90, 80))),
            )
        for arm, count in (("realtime", 3), ("delay", 0), ("no_observer", 31)):
            self.assertEqual(tally(select(self.data, suite=arm))["collision"], (count, 80))
        self.assertEqual(replay(), (180, 21173))

    def test_reports(self):
        cases = examples(self.data)
        self.assertEqual(cases["observer"].pair, cases["layer"].pair)
        self.assertTrue(cases["observer"].collision)
        self.assertEqual(cases["layer"].outcome, "stopped")
        hits = [r for r in self.data if r.suite == "held" and r.arm == "observer" and r.collision]
        self.assertEqual(len(hits), 11)
        for r in hits:
            k = r.first_report
            self.assertGreater(braking_distance(r.speed[k]), r.gap[k])

    def test_transfer(self):
        for policy, arm, stops, fast, lateral, hits in [
            ("uniad", "original", 28, (0, 31), 3, (0, 24)),
            ("uniad", "layer", 2, (0, 30), 4, (0, 24)),
            ("ltf", "original", 7, (5, 28), 25, (0, 28)),
            ("ltf", "layer", 1, (0, 31), 26, (0, 28)),
            ("ltf", "distilled", 1, (10, 30), 3, (13, 28)),
            ("ltf", "distilled_layer", 1, (0, 30), 4, (0, 28)),
        ]:
            rows = select(self.data, policy=policy, suite="transfer_panda", arm=arm)
            stats = tally(rows, transfer=True)
            self.assertEqual(
                [stats[k] for k in ("stop", "fast", "lateral", "collision")],
                [(stops, 33), fast, (lateral, 33), hits],
            )
        for arm, fast in (("original", (39, 105)), ("layer", (0, 106))):
            self.assertEqual(tally(select(self.data, suite="panda", arm=arm))["fast"], fast)

    def test_feedback(self):
        swaps = list(read_csv("swap"))
        self.assertEqual(len(swaps), 4608)
        total, history, images = decompose(swaps)
        self.assertAlmostEqual(total, 0.8664699652777776)
        self.assertEqual(round(100 * history / total), 79)
        self.assertEqual(round(100 * images / total), 21)
        data = list(read_csv("history"))
        self.assertEqual(len(data), 17280)
        delta = contrasts(data)
        self.assertAlmostEqual(delta["PhysicalAI", "S10", "strong"], -1.723, places=3)
        self.assertAlmostEqual(delta["nuScenes", "S10", "constant"], -0.246, places=3)
