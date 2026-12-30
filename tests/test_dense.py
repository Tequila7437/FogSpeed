import unittest
from copy import deepcopy
from itertools import product

import numpy as np

from fogspeed import dense as d


def samples(fog):
    a = d.a
    zero = a.bt.encode(np.zeros(200, dtype=bool))
    full = a.bt.encode(np.ones(200, dtype=bool))
    half = a.bt.encode(np.arange(200) < 100)
    rows = []
    for policy, street, seed in product(a.co.POLICIES, a.co.NUSCENES, "HJ"):
        stops = seed == "H"
        advice = {}
        for k in d.RULES:
            if stops:
                x = {"start": zero, "image": half}.get(k, full)
                advice[k] = dict(any_contact=x, immediate=zero)
        rows.append(
            dict(
                policy=policy,
                street=street,
                seed=seed,
                phase="delay",
                kind="st",
                fog=fog,
                arm="tight",
                v=[10.0] + [5.0] * 239,
                final_speed=0.0,
                signed=2.0 if stops else 0.0,
                gap=1.0 if stops else 0.0,
                outcome="stopped" if stops else "collision_lead",
                min_signed=0.0,
                report=237 if stops else None,
                report_gap=12.0 if stops else None,
                advice=advice,
            )
        )
    return rows


class DenseTests(unittest.TestCase):
    def test_denominators_and_direction(self):
        x, y = map(samples, d.METHODS)
        for r in y:
            if r["advice"]:
                r["advice"]["report_time"] = r["advice"]["image"]
        result = d.compare(x, list(reversed(y)))
        self.assertEqual(result["common_stops"], 40)
        for z in d.METHODS:
            q = result[z]
            self.assertEqual(q["replays"], 16000)
            self.assertEqual((q["stops"], q["lateral"], q["collisions"]), (40, 0, 40))
            self.assertEqual(q["advice"]["start"]["clear"], 8000)
            self.assertEqual(q["advice"]["image"]["clear"], 4000)
            self.assertEqual(q["advice"]["none"]["near"], 8000)
            self.assertEqual(q["effects"]["image"]["change"], 0.25)
            self.assertEqual(q["effects"]["report_time"]["scenes"], [0, 0, 10])
            self.assertEqual(q["effects"]["report_time"]["change"], 0.5 if z == "S10" else 0.25)
        with self.assertRaises(ValueError):
            d.compare(x, y[:-1])
        with self.assertRaises(ValueError):
            d.compare(x, [y[1], *y[1:]])

    def test_absent_report_and_outcomes(self):
        x = samples("LF10")
        q = x[0]
        q.update(report=None, report_gap=None)
        with self.assertRaises(ValueError):
            d.check(x, "LF10")
        for k in ("report_time", "image", "image_plus_3"):
            q["advice"][k] = q["advice"]["none"]
        d.check(x, "LF10")
        q.update(outcome="off_route")
        with self.assertRaises(ValueError):
            d.check(x, "LF10")
        q.update(advice={})
        self.assertEqual(d.evaluate(q), {})
        d.check(x, "LF10")

    def test_parameters_and_timing(self):
        x = samples("LF10")
        for update in (
            dict(arm="other"),
            dict(v=[0.0]),
            dict(v=[10.0] * 241),
            dict(v=[10.0] * 7, report=7),
            dict(report=238),
            dict(report=242),
            dict(fog="S10"),
            dict(report=1),
            dict(fog="LF20"),
            dict(advice={}),
            dict(v=[10.0, float("nan")]),
        ):
            bad = deepcopy(x[0])
            bad.update(update)
            with self.assertRaises(ValueError):
                d.check([bad, *x[1:]], "LF10")
        q = x[0]
        q.update(report=7, v=[10.0] * 8)
        d.check(x, "LF10")
        q.update(arm="realtime")
        with self.assertRaises(ValueError):
            d.evaluate(q)
