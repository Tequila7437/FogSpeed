"""Synthetic, balanced street comparisons."""

from pathlib import Path
import sys
from itertools import product
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import steering as st


def fixture():
    cases = []
    for s, k, f, t, a in st.entries():
        r = dict(
            policy="ltf",
            kind=k,
            phase=st.phase_for(s, k),
            street=s,
            fog=f,
            seed=t,
            arm=a,
            outcome="timeout",
            v=[3.0] * 100,
            final_speed=3.0,
        )
        if k == "st":
            r.update(
                outcome="stopped",
                signed=3.0,
                min_signed=3.0,
                gap=3.0,
                report=None,
                report_gap=None,
                first_free=180,
                first_hold=180,
                all_free=100,
            )
        else:
            if a == "g8":
                r["outcome"] = "off_route"
            if f == "LF20" and s in st.co.EIGHT + st.co.PANDASET:
                r["followers"] = dict.fromkeys(
                    ["hold", "brake", "full", "leave"], 500 if a == "g8" else 200
                )
        cases.append(r)
    return cases


class TestComparison(unittest.TestCase):
    def test_randomization(self):
        for d in ([0.0, 0.0], [1.0, 1.0], [-1.0, -0.5, 1.0], [-1.0, -0.5, 0.0, -0.5, -1.0]):
            all_draws = [
                abs(sum(a * b for a, b in zip(d, sign))) for sign in product([-1, 1], repeat=len(d))
            ]
            self.assertEqual(st.exact(d), sum(t >= abs(sum(d)) for t in all_draws) / len(all_draws))

    def test_improvement(self):
        x = fixture()
        x.reverse()
        self.assertEqual(st.check(x, ["ltf"]), 168)
        self.assertRaises(ValueError, st.check, x[1:], ["ltf"])
        self.assertRaises(ValueError, st.check, x + [x[0]], ["ltf"])
        y = st.compare(x, ["ltf"], draws=150)["ltf"]
        self.assertEqual(y["nl"]["contrasts"]["lateral"]["change"], -1.0)
        self.assertEqual(y["nl"]["contrasts"]["lateral"]["permutation"], 2**-20)
        self.assertEqual(y["st"]["contrasts"]["joint"]["change"], 0.0)
        self.assertAlmostEqual(y["followers"]["hold"]["change"], -0.15)
        self.assertEqual(y["nl"]["totals"]["turn"]["clean"], 42)


if __name__ == "__main__":
    unittest.main()
