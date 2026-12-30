import unittest
import numpy as np
from fogspeed import adoption as s


class Adoption(unittest.TestCase):
    def test_delays(self):
        t = np.array([[0.0, 0.05, 0.05002, 0.11], [1.0, 1.0, 1.0, 1.0]])
        self.assertEqual(s.onset("individual_start", t, 7).tolist(), [[0, 1, 2, 3], [20] * 4])
        self.assertEqual(s.onset("mean_start", t, 7).tolist(), [[2] * 4, [20] * 4])
        self.assertEqual(s.onset("mean_report", t, 7).tolist(), [[16] * 4, [34] * 4])
        self.assertEqual(s.onset("individual_report", t, 7).tolist(), [[14, 15, 16, 17], [34] * 4])
        self.assertTrue((s.onset("report_time", t, 7) == 14).all())
        for bad in [[], [1.0], [[np.nan]], [[-0.1]]]:
            with self.assertRaises(ValueError):
                s.delays(bad, False)
        with self.assertRaises(ValueError):
            s.onset("individual_start", t, None)
        with self.assertRaises(ValueError):
            s.onset("unknown", t, 7)

    def test_braking_order(self):
        sim = s.a.pt.ba.b.simulator()
        u = np.full((4, 2), 5.0)
        x = np.tile([-12.0, -20.0], (4, 1))
        p = dict(v0=u, tau=np.full_like(u, 1.0), rvis=np.full_like(u, 0.01), bmax=np.full_like(u, 3.0))
        plan = sim.S.leader_track([0.0, 1.0], [5.0, 5.0], horizon=5.0)
        law = dict(sim.C.IDM, L=4.0)
        t = np.array([[0, 0], [0, 99], [99, 0], [99, 99]])
        cap = np.full_like(u, 1.0)
        out = s.contacts(plan, p, law, x, u, cap, t)
        self.assertEqual(out.tolist(), [False, True, False, False])
        self.assertEqual(x[0].tolist(), [-12.0, -20.0])
        self.assertEqual(u[0].tolist(), [5.0, 5.0])
        for bad in (t - 1, t.astype(float), t[:-1]):
            with self.assertRaises(ValueError):
                s.contacts(plan, p, law, x, u, cap, bad)
        with self.assertRaises(ValueError):
            s.contacts(plan, p, law, x * 0, u, cap, t)

    def test_contrasts(self):
        x = np.zeros((4, 4, 10, 200), int)
        x[:, 0] = 4
        x[:, 1] = 2
        x[:, 2] = 6
        q = s.totals(x, 100)
        self.assertEqual(q["counts"]["individual_start"], 32000)
        self.assertEqual(q["joint"]["individual_start"]["ci"], [0.5, 0.5])
        self.assertEqual(q["contrasts"]["start_vs_report"]["ci"], [0.25, 0.25])
        self.assertEqual(q["contrasts"]["individual_vs_mean"]["median"], -0.25)
        self.assertEqual(q["contrasts"]["individual_vs_mean"]["omit_largest"], -0.25)
        self.assertEqual(q["adjusted"]["start_vs_report"], 0.0625)
        with self.assertRaises(ValueError):
            s.totals(x[:2], 100)
        with self.assertRaises(ValueError):
            s.totals(x * 2, 100)

    def test_missing(self):
        z = {k: "sample" for k in s.a.ff.FIELDS}
        z.update(report=7)
        s.verify(z, dict(z, batch=0), False)
        with self.assertRaises(ValueError):
            s.verify(z, dict(z, batch=0, start={}), False)
