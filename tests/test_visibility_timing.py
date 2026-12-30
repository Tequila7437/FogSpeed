"""Known answers for the delay grid and the paired decomposition."""

from itertools import product
import unittest

import numpy as np
from fogspeed import visibility_timing as vt
from fogspeed.traffic_clock import evolve


class TimingTests(unittest.TestCase):
    def test_vehicle_and_driver_axes(self):
        known = np.arange(200) < 173
        mask = vt.bt.encode(known)
        model = vt.co.POLICIES[0]
        index = {}
        for site, weather, seed in product(vt.co.NUSCENES, vt.co.STOP, "HJ"):
            for i, arm in enumerate(vt.ARMS):
                row = {}
                if i != 1:
                    for j, delay in enumerate(vt.DELAYS):
                        y = 110 + 5 * i - 7 * j + 2 * i * j
                        row[delay] = dict(contact_free=vt.bt.encode(np.arange(200) < y), joint=mask)
                index[model, "st", site, weather, seed, arm] = row
        out = vt.tabulate(index, [model], 60)
        self.assertEqual(out["stops"], [80, 0, 80, 80])
        d = out["contact_free"]
        self.assertEqual(d["counts"][1][0], 0)
        self.assertEqual(d["counts"][2][0], 80 * 120)
        self.assertEqual(d["counts"][0][2], 80 * 96)
        self.assertEqual(d["counts"][2][2], 80 * 114)
        self.assertEqual(d["changes"], [[0, 0], [0, 320]])
        self.assertAlmostEqual(d["effects"]["both"]["change"], 0.02)
        self.assertAlmostEqual(d["effects"]["drivers"]["change"], -0.07)
        self.assertAlmostEqual(d["effects"]["interaction"]["change"], 0.04)
        self.assertEqual(d["effects"]["both"]["p"], 2 / 64)
        self.assertEqual(out["joint"]["effects"]["both"]["p"], 1.0)
        self.assertEqual(out["joint"]["counts"][2][2], 80 * 173)
        self.assertEqual(vt.permute([3, -3, 2, -2, 6, -6]), 1.0)
        with self.assertRaises(ValueError):
            vt.permute([])

    def test_switch_and_direction(self):
        sim = vt.b.simulator()
        track = sim.S.leader_track([0.0, 4.0], [0.0, 0.0], horizon=4)
        x = np.array([[-22.0], [-9.0], [-50.0]])
        v = np.full_like(x, 6.0)
        fp = dict(v0=v, tau=np.full_like(v, 1.0), bmax=np.full_like(v, 8.0), rvis=np.full_like(v, 0.01))
        law = dict(sim.C.IDM, L=4.0)
        cap = np.full_like(x, 1.96)
        contacts = []
        for j, delay in enumerate(vt.DELAYS):
            tick = vt.alert.step(delay, None)
            self.assertEqual(tick, 20 * j)
            hit, risk, path = vt.alert.integrate(track, fp, law, x, v, cap, tick, True)
            _, risk2, hit2 = evolve(track, law, fp, x.copy(), v.copy(), switch=float(j), target=cap)
            self.assertTrue(np.array_equal(hit2.any(axis=1), hit))
            self.assertTrue(np.array_equal(risk2[:, 0], risk))
            self.assertLess(path[tick][1][-1, 0], 6.0)
            if tick:
                self.assertEqual(path[tick - 1][1][-1, 0], 6.0)
            contacts.append(hit.tolist())
        self.assertEqual(contacts[-1], [True, True, False])
        self.assertEqual(contacts[0], [False, True, False])
        with self.assertRaises(ValueError):
            vt.replay({"arm": "late1", "kind": "nl"})
        with self.assertRaises(ValueError):
            vt.replay({"arm": "g8", "kind": "st"}, ("late",))


if __name__ == "__main__":
    unittest.main()
