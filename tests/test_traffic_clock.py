"""Check continuous visibility and the original longitudinal update."""

import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import traffic_clock as tc


class Continuous(unittest.TestCase):
    def test_original(self):
        d = tc.simulator()
        p = d.D.make_pop(K=8, N=3)
        law = dict(d.C.IDM, T=p["T"])
        u = d.S.follower_params(p, 10, dict(d.D.CONFIGS_D["d_main"]))
        x = -np.cumsum(law["s0"] + law["T"] * u["v0"] + law["L"], axis=1)
        leader = d.S.leader_track([0, 1, 4, 10], [8.0, 8.0, 0.0, 0.0], horizon=20)
        original = d.D.simulate(leader, u, idm=law, x_init=x, v_init=u["v0"])
        (xx, vv, _), risk, hit = tc.evolve(leader, law, u, x, u["v0"])
        self.assertTrue(risk.any() and hit.any())
        self.assertTrue(np.array_equal(hit, original["collided"]))
        self.assertTrue(np.array_equal(risk, original["conflict"]))
        self.assertTrue(np.array_equal(xx, original["_state"]["x"]))
        self.assertTrue(np.array_equal(vv, original["_state"]["v"]))

    def test_wait(self):
        d = tc.simulator()
        params = {
            key: np.full((1, 1), n, float) for key, n in dict(v0=6, tau=0.75, bmax=4, rvis=10).items()
        }
        leader = d.S.leader_track([0, 0.5], [6.0, 6.0], horizon=0.5)
        x = np.array([[-12.0]])
        v = np.array([[6.0]])
        clock = (np.ones_like(x, bool), np.full_like(x, -0.1))
        (y, w, _), _, _ = tc.evolve(leader, d.C.IDM, params, x, v, clock)
        self.assertEqual(w[0, 0], 6.0)
        self.assertAlmostEqual(y[0, 0], -9.0)
        (_, fast, _), _, _ = tc.evolve(leader, d.C.IDM, params, x, v, None)
        self.assertLess(fast[0, 0], 6.0)
        self.assertEqual(v[0, 0], 6.0)


if __name__ == "__main__":
    unittest.main()
