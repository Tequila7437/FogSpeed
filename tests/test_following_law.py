"""Known accelerations, paired changes and conflict boundaries."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import following_law as law


class FollowingLaw(unittest.TestCase):
    def test_equations(self):
        p = dict(s0=2.0, a=1.0, b=2.0, T=1.0, delta=4.0)
        v = np.array([4.0, 4.0, 4.0, 8.0, 8.0, 12.0, 12.0])
        d = np.array([6.0, 3.0, 12.0, 10.0, 5.0, 14.0, 7.0])
        expected = [
            0.0,
            -3.0,
            0.9375 * (1 - 0.5 ** (2.0 / 0.9375)),
            0.0,
            -3.0,
            -2.0 * (1 - 4 / 9),
            -2 * (1 - 4 / 9) - 3,
        ]
        actual = law.improved(d, v, np.zeros_like(v), np.full_like(v, 8.0), p)
        np.testing.assert_allclose(actual, expected, rtol=1e-13)
        ref = law.simulator().S.a_iidm(d, v, np.zeros_like(v), np.full_like(v, 8.0), p)
        np.testing.assert_allclose(actual, ref, rtol=1e-13)

    def test_same_engine(self):
        sim = law.simulator()
        original = sim.D.S.a_idm
        alt = law.engine()
        self.assertIs(original, sim.D.S.a_idm)
        self.assertIsNot(sim.D.S, alt.S)
        self.assertIs(alt.S.a_idm, law.improved)
        t = np.arange(4) * 0.05
        lead = t, np.full(4, 5.0), t * 5.0, np.ones(4, dtype=bool)
        a = np.full((1, 1), 5.0)
        p = dict(tau=a * 0.2, rvis=a * 10, bmax=a, v0=a)
        opt = dict(idm=dict(sim.C.IDM, T=2.0), v_init=a, s_init=a * 0 + 12.0)
        v = alt.simulate(lead, p, **opt)["_state"]["v"]
        self.assertAlmostEqual(v[0, 0], 5.0)
        self.assertLess(sim.D.simulate(lead, p, **opt)["_state"]["v"][0, 0], 5.0)
        hidden = dict(p, rvis=a * 0.01)
        np.testing.assert_array_equal(
            sim.D.simulate(lead, hidden, **opt)["_state"]["v"],
            alt.simulate(lead, hidden, **opt)["_state"]["v"],
        )

    def test_thresholds(self):
        t = np.full((200, 10), np.inf)
        d = np.zeros_like(t)
        impact = np.full_like(t, np.nan)
        t[:3, 0] = [1.0, 1.5, 2.0]
        d[:3, 1] = [3.0, 3.4, 4.0]
        impact[4, 0] = 1.0
        mask = np.isfinite(impact)
        q = dict(
            min_ttc=t, max_drac=d, impact=impact, collided=mask, conflict=(t < 1.5) | (d > 3.4) | mask
        )
        r = law.score(q)
        self.assertEqual(r["counts"], [[2, 3], [1, 2], [3, 4], [4, 5], [2, 4], [2, 2]])
        self.assertEqual(r["no_contact"], 199)
        with self.assertRaises(ValueError):
            law.score(dict(q, conflict=mask))

    def test_changes(self):
        rows = []
        for k in law.cohort.NUSCENES:
            for i in range(8):
                for a, n in (("orig", 70), ("g8", 30), ("late2", 50)):
                    r = dict(
                        street=k, kind="st", fog="S20", policy="ltf", test="approach", seed=str(i), arm=a
                    )
                    if i < 6 or a == "late2":
                        r["law"] = {x: dict(counts=[[n, n]] * 6) for x in law.LAWS}
                    rows.append(r)
        v = law.compare(rows, "approach", draws=12)
        self.assertAlmostEqual(v["orig/g8"]["standard"][0]["change"], 0.15)
        r = v["g8/late2"]["equilibrium"][1]
        self.assertAlmostEqual(r["change"], 0.1125)
        self.assertAlmostEqual(r["conditional"]["change"], 0.1)
        self.assertEqual(r["conditional"]["n"], 12000)
        with self.assertRaises(ValueError):
            law.compare(rows[:-1], "approach", draws=10)
        fixed = [
            dict(
                street=k,
                test="PandaSet",
                policy="ltf",
                fog="S10",
                seed="A",
                kind="st",
                arm="g8",
                no_contact=dict(single=3, platoon=5, fixed=9),
            )
            for k in law.cohort.PANDASET
        ]
        scores = law.compare(fixed, "PandaSet", draws=10)
        self.assertAlmostEqual(scores["single"]["change"], 0.01)
        self.assertAlmostEqual(scores["fixed"]["change"], -0.02)


if __name__ == "__main__":
    unittest.main()
