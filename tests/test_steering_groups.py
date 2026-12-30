"""Exact checks for shared-road comparisons."""

import unittest
from itertools import product
from fogspeed import steering_groups as g


class SteeringGroups(unittest.TestCase):
    def test_flip(self):
        for ds in ([2, 0, 1, -1], [0, 0, 0], [4, -2, 0, 1, 3, 3], [1] * 8):
            expected = sum(
                abs(sum(s * v for s, v in zip(signs, ds))) >= abs(sum(ds))
                for signs in product((-1, 1), repeat=len(ds))
            ) / 2 ** len(ds)
            self.assertEqual(g.probability(ds), expected)
        self.assertEqual(g.sign_test([0] * 6), 1.0)
        self.assertEqual(g.sign_test([0] + [1] * 8), 2.0 / 256)

    def test_clips(self):
        scores = {"a": [2, 2, 0], "b": [2, 1, 2], "c": [2, 0, 1]}
        blocks = g.grouped(scores, [("a", "b"), ("c",)])
        self.assertEqual(blocks[0], dict(pairs=4, original=3, changed=2))
        for bad in ([("a", "b"), ("b", "c")], [("a", "c")]):
            with self.assertRaises(ValueError):
                g.grouped(scores, bad)

    def test_units(self):
        for rule, count in (("scene", 21), ("log", 17), ("session", 8)):
            n, p = g.roads.units(g.STREETS, rule)
            self.assertEqual(len(n) + len(p), count)
            self.assertEqual(
                g.grouped({s: [2, 1, 1] for s in g.STREETS}, n + p)[-1]["pairs"], 2 * len(p[-1])
            )
