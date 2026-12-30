"""Check a matched platoon with a known initial gap, stop and collision."""

import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import exposure as e


class Exposure(unittest.TestCase):
    def test_geometry(self):
        fp = dict(v0=np.full((2, 3), 6.0), tau=np.full((2, 3), 1.2), rvis=np.full((2, 3), 6.0))
        x = -np.ones((2, 3))
        v = np.ones_like(x)
        idm = dict(s0=2.0, L=5.0, T=np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]))
        for mode in e.MODES:
            p, a, b = e.alter(fp, idm, x, v, mode)
            self.assertTrue(np.all(p["tau"] == (0 if mode in ("immediate", "continuous") else 1.2)))
            self.assertTrue(np.all(p["rvis"] == (np.inf if mode == "continuous" else 6)))
            if mode == "unsettled":
                self.assertEqual(a[0].tolist(), [-13.0, -32.0, -57.0])
                np.testing.assert_equal(b, 6.0)
            else:
                np.testing.assert_equal(a, x)
                np.testing.assert_equal(b, v)
            a[:] = b[:] = 0
        np.testing.assert_equal(x, -1.0)
        np.testing.assert_equal(v, 1.0)
        np.testing.assert_equal(fp["rvis"], 6.0)
        np.testing.assert_equal(fp["tau"], 1.2)
        with self.assertRaises(ValueError):
            e.alter(fp, idm, x, v, "other")

    def test_limit(self):
        sim = e.simulator()
        track = sim.S.leader_track([0.0, 10.0], [0.0, 0.0], horizon=10.0)
        fp = {k: np.full((200, 10), z) for k, z in dict(v0=10.0, tau=3.0, rvis=8.0, bmax=6.0).items()}
        idm = dict(sim.C.IDM, T=np.ones((200, 10)))
        pos = -np.broadcast_to(np.arange(1, 11) * 35.0, (200, 10))
        speed = np.full_like(pos, 10.0)
        collision = []
        for mode in e.MODES[:3]:
            p, x, v = e.alter(fp, idm, pos, speed, mode)
            state = sim.D.simulate(track, p, idm=idm, x_init=x, v_init=v)
            self.assertTrue(np.all(state["init_aware"] == (mode == "continuous")))
            collision.append(int(state["collided"][:, 0].sum()))
        self.assertEqual(collision, [200, 200, 0])

    def test_weights(self):
        def item(i, n, c):
            return dict(
                street=e.co.NUSCENES[i],
                arm=e.ARMS[n],
                fog="S10",
                seed="H",
                baseline=None if c is None else dict(conflict=[c] + [2] * 9, contact=[1] * 10),
            )

        group = [
            item(i, n, c) for i, q in enumerate([[None, 12, 24], [1, None, 5]]) for n, c in enumerate(q)
        ]
        ids = list(e.co.NUSCENES[:2])
        a, b, c, d = e.group_values(group, "baseline", ids)
        self.assertEqual(b.tolist(), [[0, 188, 176], [199, 0, 195]])
        self.assertEqual(c.tolist(), [1, 0])
        ci = e.pairs_ci(c * 200, d[:, 0, 0], d[:, 1, 0], ids, "log", 100)
        self.assertAlmostEqual(ci["change"], 0.06)
        self.assertEqual(ci["ci"], [0.06, 0.06])
        self.assertEqual(ci["clusters"], 1)
        with self.assertRaises(ValueError):
            e.group_values(group[:-1], "baseline", ids)
        with self.assertRaises(ValueError):
            e.group_values(group + [group[0]], "baseline", ids)


if __name__ == "__main__":
    unittest.main()
