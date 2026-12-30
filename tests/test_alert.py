import unittest
from unittest.mock import patch
import numpy as np
from fogspeed import alert as a


class AlertTests(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(a.step("report_time", 7), 14)
        self.assertIsNone(a.step("report_time", None))
        self.assertIsNone(a.step("none", 7))
        self.assertEqual(a.step("start", None), 0)
        self.assertEqual([a.step(x, 7) for x in ("1s", "2s", "3s")], [20, 40, 60])
        with self.assertRaises(ValueError):
            a.step("report_time", -1)

    def test_switch_and_conflict(self):
        sim = a.pt.ba.b.simulator()
        track = sim.S.leader_track([0, 2], [0.0, 0.0], horizon=2)
        x = np.array([[-13.0], [-9.0], [-40.0]])
        v = np.full_like(x, 6.0)
        q = dict(v0=v, tau=np.full_like(v, 1.0), bmax=np.full_like(v, 8.0), rvis=np.full_like(v, 0.01))
        law = dict(sim.C.IDM, L=4.0)
        cap = np.full_like(x, 1.96)

        def test(tick):
            return a.integrate(track, q, law, x, v, cap, tick, True)

        no, close, path = test(None)
        self.assertEqual(no.tolist(), [True, True, False])
        self.assertEqual(close.tolist(), [True, True, False])
        self.assertTrue(np.array_equal(v, path[0][1]))
        self.assertAlmostEqual(path[0][0][-1, 0], -39.7)
        early, _, fast = test(0)
        self.assertLess(fast[0][1][-1, 0], 6.0)
        later, _, slow = test(20)
        self.assertTrue(later[1])
        self.assertEqual(path[19][1].tolist(), slow[19][1].tolist())
        self.assertEqual(path[19][0].tolist(), slow[19][0].tolist())
        self.assertLess(slow[20][1][-1, 0], 6.0)
        self.assertLess(fast[20][0][-1, 0], slow[20][0][-1, 0])
        with self.assertRaises(ValueError):
            test(40)
        self.assertTrue((v == 6.0).all())

    def test_old_path(self):
        sim = a.pt.ba.b.simulator()
        f = sim.S.population(K=7, N=10, seed=1)
        q = sim.S.follower_params(f, 20, sim.D.CONFIGS_D["d_main"])
        track = sim.S.leader_track([0, 2, 4], [10.0, 9.0, 0.0], horizon=15)
        law = dict(sim.C.IDM, T=sim.D.sample_T(7, 10, seed=3))
        x = -np.arange(1.0, 11.0)[None, :] * np.linspace(11.0, 30.0, 7)[:, None]
        u = np.full_like(x, 10.0)
        cap = np.minimum(q["v0"], 3.65)
        for tick in (None, 0):
            hit, conflict, path = a.integrate(track, q, law, x, u, cap, tick, True)
            ref = sim.D.simulate(
                track,
                q if tick is None else dict(q, v0=cap),
                idm=law,
                x_init=x.copy(),
                v_init=u.copy(),
                keep_traj=7,
            )
            np.testing.assert_array_equal(ref["collided"].any(1), hit)
            np.testing.assert_array_equal(ref["conflict"][:, 0], conflict)
            for i, (xi, vi) in enumerate(path):
                np.testing.assert_array_equal(ref["traj"][i][1], xi)
                np.testing.assert_array_equal(ref["traj"][i][2], vi)

    def test_direction_and_denominator(self):
        ok = a.bt.encode(np.zeros(200, dtype=bool))
        bad = a.bt.encode(np.ones(200, dtype=bool))
        no = dict(any_contact=ok, immediate=ok)
        yes = dict(any_contact=bad, immediate=bad)
        model = a.co.POLICIES[0]
        rows = []
        for s, f, k in a.product(a.co.NUSCENES, a.co.STOP, "HJ"):
            z = dict(policy=model, street=s, fog=f, seed=k, report=7)
            if k == "J":
                z.update(start=no, none=yes, report_time=yes)
            rows.append(z)
        with patch.object(a, "check", return_value=dict(enumerate(rows))):
            out = a.totals(rows, 1, [model], draws=200)
        self.assertEqual(out["all"]["start"]["without_contact"], 8000)
        self.assertEqual(out["with_report"]["report_time"]["without_contact"], 0)
        self.assertEqual(out["reports"], 40)
        self.assertAlmostEqual(out["primary"]["change"], 0.5)
        self.assertAlmostEqual(out["median_report"], 0.7)
        self.assertAlmostEqual(out["primary"]["p"], 2 / 64)
