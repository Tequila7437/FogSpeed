"""Checks for the distribution of travel under fixed mixture probabilities."""

import unittest
import numpy as np

from fogspeed import travel_by_visibility as v


class TravelByVisibility(unittest.TestCase):
    def setUp(self):
        def pair(m, s):
            return np.tile([float(m), float(s)], (v.N, 1))

        self.values = {
            "ten": pair(10, 1),
            "20_to_10": pair(5, 0),
            "faster": pair(20, 0),
            "slower": pair(4, 1),
        }
        self.mixes = {k: {"slower": 0.625, "faster": 0.375} for k in v.FAMILIES}

    def test_strata(self):
        a = v.combine(self.mixes, self.values)
        s = v.split([({"fog": "S10"}, a), ({"fog": "LF20"}, None), ({"fog": "S40"}, a)])
        self.assertEqual(s["all"]["preset"]["meters"], 10)
        self.assertEqual(s["all"]["preset"]["contacts"], 150)
        self.assertEqual(s["all"]["preset"]["successes"], 250)
        self.assertEqual(s["all"]["pairs"], 600)
        self.assertEqual(s["20"], {"pairs": 200, "replays": 0})
        self.assertAlmostEqual(s["10"]["visibility"]["success_percent"], 100.0)
        self.assertAlmostEqual(s["all"]["visibility"]["success_percent"], 200 / 3)
        self.assertAlmostEqual(s["all"]["single"]["successes"], 0.0)

    def test_before_contact(self):
        q = [({"fog": f"S{vis}"}, {"ten": vis / 2, "a": 8, "b": 16}) for vis in v.VIS]
        ans = v.before_contact(q, {"a": 0.25, "b": 0.75})
        self.assertEqual([ans[str(x)]["preset"] for x in v.VIS], [14.0, 14.0, 14.0])
        self.assertEqual(ans["40"]["visibility"], 20.0)
        with self.assertRaises(ValueError):
            v.before_contact(q[:2], {"a": 0.25, "b": 0.75})

    def test_invalid(self):
        self.assertIsNone(v.combine(self.mixes, None))
        self.mixes["fixed"]["slower"] = 1.2
        with self.assertRaises(ValueError):
            v.combine(self.mixes, self.values)
        with self.assertRaises(ValueError):
            v.split([({"fog": "S50"}, None)])

    def test_paired_resampling(self):
        a = v.combine(self.mixes, self.values)
        rows = [({"fog": f"S{vis}", "street": j}, a) for j in "ab" for vis in v.VIS]
        ans = v.sampled(rows, [["a"], ["b"]], 100)
        for vis in v.VIS:
            self.assertEqual(ans[str(vis)]["update"], [[0.0, 0.0], [37.5, 37.5]])
            self.assertEqual(ans[str(vis)]["single"], [[5.0, 5.0], [100.0, 100.0]])

    def test_weights_all_conditions(self):
        def values(a, b):
            z = {key: np.tile([8.0, 0.0], (v.N, 1)) for opts in v.FAMILIES.values() for key in opts}
            z["ten"] = np.tile([10.0, 1.0], (v.N, 1))
            z["10"] = np.tile([float(a), 1.0], (v.N, 1))
            z["40"] = np.tile([float(b), 0.0], (v.N, 1))
            return z

        rows = [({}, values(2, 18)), ({}, values(6, 22)), ({}, None)]
        weights = v.fit(rows)
        for family in v.FAMILIES:
            self.assertEqual(weights[family], {"10": 0.625, "40": 0.375})
        np.testing.assert_allclose(v.combine(weights, rows[0][1])[0, 2:], [[8.0, 0.625]] * 3)
        np.testing.assert_allclose(v.combine(weights, rows[1][1])[0, 2:], [[12.0, 0.625]] * 3)
