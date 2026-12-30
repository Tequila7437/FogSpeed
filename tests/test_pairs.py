"""Known joint and conditional changes on matched approaches."""

import unittest

from fogspeed import pairs


def run(i, ok, n, arm):
    return dict(
        policy="uniad",
        street=str(i),
        seed="H",
        fog="S10",
        kind="st",
        arm=arm,
        outcome="stopped" if ok else "off_route",
        gap=1.0,
        signed=1.0,
        first_free=n,
    )


class PairTest(unittest.TestCase):
    def test_switches_and_rear_risk_can_move_in_opposite_directions(self):
        left = [run(i, i < 2, n, "orig") for i, n in enumerate([150, 50, 0, 0])]
        right = [run(i, i in (0, 2), n, "g8") for i, n in enumerate([100, 0, 150, 0])]
        v = pairs.difference(left, right[::-1])
        self.assertEqual(v["conditional"], [0.75, 0.5])
        self.assertEqual(v["joint"], [200, 250])
        self.assertEqual(v["one_sided_counts"], [50, 150])
        self.assertEqual(v["change"], 0.0625)
        self.assertEqual(v["shared_change"], -0.0625)
        self.assertEqual(v["one_sided_change"], 0.125)
        rev = pairs.difference(right, left)
        for name in ("change", "shared_change", "one_sided_change"):
            self.assertEqual(rev[name], -v[name])

    def test_no_jointly_eligible_pair(self):
        a, b = [run(1, False, 0, "orig")], [run(1, True, 0, "g8")]
        self.assertEqual(pairs.difference(a, b)["conditional"], [None, None])
        self.assertEqual(pairs.difference(b, b)["conditional"], [0, 0])
        self.assertRaises(ValueError, pairs.difference, a, a + a)
        self.assertRaises(ValueError, pairs.difference, a, [])
        self.assertRaises(ValueError, pairs.difference, a, [dict(b[0], policy="ltf")])
        self.assertRaises(ValueError, pairs.difference, a, [dict(a[0], first_free=1)])
        self.assertRaises(ValueError, pairs.difference, a, [dict(b[0], first_free=201)])


if __name__ == "__main__":
    unittest.main()
