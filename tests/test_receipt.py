"""Synthetic matched updates with a known within-fog slope."""

from pathlib import Path
import sys
import unittest
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import receipt as rc


def make():
    rows = []
    for m, model in enumerate(rc.co.POLICIES):
        for j, s in enumerate(rc.co.NUSCENES):
            for i, f in enumerate(rc.co.STOP):
                for seed in ("H", "J"):
                    for delay in (0, 1, 2, 3):
                        v = [10.0 - 0.02 * k for k in range(90)]
                        free = 150
                        if delay:
                            d = j - 5 + i + m
                            v[10 * delay] += d
                            free -= 2 * d - 3 * i
                        rows.append(
                            dict(
                                policy=model,
                                kind="st",
                                street=s,
                                fog=f,
                                seed=seed,
                                outcome="stopped",
                                gap=1.0,
                                signed=1.0,
                                first_free=free,
                                v=v,
                                phase="report" if delay else "cross",
                                arm="late" + str(delay) if delay else "g8",
                            )
                        )
    return rows


class Timing(unittest.TestCase):
    def test_slope(self):
        sample = make()
        for seconds in (2, 1, 3):
            a = rc.analyze(sample[::-1], seconds, draws=100)
            self.assertEqual(a["n"], 320)
            self.assertAlmostEqual(a["slope"], 0.01)
            for x in [*a["ci"], *a["omit_policy"].values(), *a["omit_block"]]:
                self.assertAlmostEqual(x, 0.01)
            json.dumps(a, allow_nan=False)
            x = a["policies"]["alpamayo"]["stops"]
            self.assertEqual(x["median_difference"], 1.0)
            self.assertEqual((x["slower"], x["tied"], x["faster"]), (28, 8, 44))
            self.assertAlmostEqual(x["conflict"], -0.0125)
        for r in sample:
            r["first_free"] = 200 - r["first_free"]
        self.assertAlmostEqual(rc.analyze(sample, 2, draws=100)["slope"], -0.01)

    def test_missing(self):
        a = make()
        for q in a:
            if q["arm"] == "late2" and q["seed"] == "H":
                q["v"] = q["v"][:20]
            if q["policy"] == "ltf" and q["arm"] == "late2":
                q.update(first_free=0, outcome="off_route")
        b = rc.analyze(a, 2, draws=40)
        self.assertEqual(b["n"], 120)
        self.assertEqual(b["policies"]["ltf"]["stops"], {"n": 0})
        self.assertEqual(b["policies"]["uniad"]["missing_stop"], 40)
        with self.assertRaises(ValueError):
            rc.analyze(a[1:], 2, draws=25)
        with self.assertRaises(ValueError):
            rc.analyze(a + a[:1], 2, draws=25)
        self.assertTrue(np.isnan(rc.slopes([], np.ones((1, 10)))[0]))

    def test_weighted_median(self):
        w = np.array([[2, 4] + [0] * 8, [1, 1] + [0] * 8, [1, 0] + [0] * 8])
        x = [
            dict(street=s, early=0, delayed=d, speed=d, conflict=None)
            for d, s in zip((0.0, 2.0), rc.co.NUSCENES)
        ]
        np.testing.assert_allclose(
            rc.statistics(x, dict(test=w))["test"]["difference"],
            np.quantile([2.0, 1.0, 0.0], [0.025, 0.975]),
        )


if __name__ == "__main__":
    unittest.main()
