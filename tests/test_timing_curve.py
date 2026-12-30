"""Paired rates and bounds at the first relevant camera frame."""

import unittest
import numpy as np
from fogspeed import timing_curve as c


class CurveTests(unittest.TestCase):
    def test_bootstrap_keeps_shared_platoons(self):
        rows = [{"street": k} for k in c.a.cohort.NUSCENES]
        flags = np.zeros((10, 3, 200), dtype=bool)
        flags[:, 0, :50] = True
        flags[:, 1, 50:] = True
        flags[:3, 2, :] = True
        sample, deleted = c.resample(rows, flags, 123)
        group = c.blocks(rows)
        b, p = c.weights(123)
        np.testing.assert_allclose(sample[:, 0], p[:, :50].sum(axis=1) / 2)
        np.testing.assert_allclose(sample[:, 0] + sample[:, 1], 100)
        for i in range(len(b)):
            ids = [j for g, w in zip(group, b[i]) for _ in range(w) for j in g]
            self.assertAlmostEqual(sample[i, 2], 100 * sum(j < 3 for j in ids) / len(ids))
        np.testing.assert_allclose(deleted[:, 0], 25.0)

    def test_contact_and_failed_stop(self):
        a = dict(street="abc", seed="H", policy="p", report=57, fog="LF20")
        b = dict(a, seed="J", report=None)
        flags = [c.a.encode(np.arange(200) < n) for n in (0, 1, 2)]
        for key in c.RULES:
            a[key] = {str(k): [flags[int(k >= 50)], flags[2], 30.0] for k in c.a.ticks(57)}
        events = {c.case(a): dict(start=[], report_time=[[0, 50]]), c.case(b): {}}
        m = c.matrices([a, b], events)
        d = c.summarize([a, b], m, [0, 1], False, 0)
        self.assertEqual([d["pairs"], d["replays"]], [400, 200])
        self.assertEqual([d["ten"]["rate"][0], d["ten"]["success"][c.INDEX[0]]], [50.0, 199])
        self.assertEqual(d["ten"]["latest"], -2.75)
        self.assertEqual(d["upper"][c.INDEX[-50]], 199)
        self.assertIsNone(d["upper"][-1])
        self.assertEqual(d["clipped"][0], 1)
        self.assertEqual(d["clipped"][c.INDEX[-100]], 0)
        self.assertEqual(d["at_start"][c.INDEX[-100]], 1)
        a["standard"]["50"][0] = flags[0]
        with self.assertRaises(ValueError):
            c.matrices([a, b], events)

    def test_no_qualifying_stops(self):
        row = dict(street="q", seed="H", policy="p", report=None, fog="S10")
        m = c.matrices([row], {c.case(row): {}})
        d = c.summarize([row], m, [0], False, 0)
        self.assertIsNone(d["standard"]["latest"])
        self.assertIsNone(d["ten"]["distance"])
        self.assertEqual(set(d["ten"]["success"]), {0})

    def test_individual_changes(self):
        x = np.array([1, 1, 1, 0], dtype=bool)
        y = np.array([0, 1, 0, 1], dtype=bool)
        self.assertEqual(c.paired(x, y), dict(win=2, loss=1))
