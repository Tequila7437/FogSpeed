"""Check each type of denominator with a known set of four-policy outcomes."""

import unittest
from test_matched import scenario
from fogspeed import risk


class RiskCounts(unittest.TestCase):
    def setUp(self):
        self.cases = list(scenario(("cross", "fog", "conventional", "panda", "transfer")))

    def test_denominators(self):
        x = next(
            r for r in self.cases if r["phase"] == "cross" and r["kind"] == "nl" and r["arm"] == "orig"
        )
        x.update(v=[10.0] * 28, outcome="off_route")
        a = risk.table(self.cases)
        self.assertEqual(a["alpamayo"]["orig"]["empty"]["fast"], [89, 89])
        self.assertEqual(a["alpamayo"]["orig"]["empty"]["failure"], [89, 90])
        self.assertEqual(a["alpamayo"]["orig"]["empty"]["lateral"], [1, 90])
        self.assertEqual(a["uniad"]["orig"]["approach"]["collision"], [80, 80])
        for q in a.values():
            self.assertEqual(q["g8"]["joint"], [12800, 16000])
            self.assertEqual(q["orig"]["joint"], [0, 16000])
            self.assertEqual(q["orig"]["follower_conflicts"]["LF20"]["hold"], [15200, 38000])
            self.assertEqual(q["g8"]["follower_conflicts"]["S20"]["full"], [11400, 38000])

    def test_coverage(self):
        for invalid in (self.cases[1:], self.cases + self.cases[:1]):
            with self.assertRaises(ValueError):
                risk.table(invalid)
        leader = next(r for r in self.cases if r["phase"] == "panda" and "followers" in r)
        leader["followers"]["hold"] = 2001
        with self.assertRaises(ValueError):
            risk.table(self.cases)


if __name__ == "__main__":
    unittest.main()
