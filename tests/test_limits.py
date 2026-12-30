"""Travel, event counts and changes between paired speed limits."""

import unittest
import numpy as np
from fogspeed import limits as m


class SpeedLimits(unittest.TestCase):
    def test_fixed_limit_and_driver_choice(self):
        p = dict(v0=np.resize([1.0, 3.5, 10.0], (200, 10)), rvis=np.ones((200, 10)))
        np.testing.assert_array_equal(m.speeds(p, 10, "3.5")["v0"][0, :3], [1, 3.5, 3.5])
        np.testing.assert_array_equal(m.speeds(p, 10, "20")["v0"], m.speeds(p, 20, "ten")["v0"])
        np.testing.assert_array_equal(p["v0"][0, :3], [1, 3.5, 10])
        self.assertRaises(ValueError, m.speeds, p, 10, "0")

    def test_whole_platoon_and_first_follower(self):
        x = np.ones((200, 10))
        t = np.full_like(x, np.nan)
        t[:10, -1] = 12
        t[:2, 0] = 10
        a = dict(
            t_crash=t,
            impact=t,
            collided=np.isfinite(t),
            conflict=np.isfinite(t),
            min_ttc=40 * x,
            max_drac=0.25 * x,
            traj=[(j / 20, x + 2.5 * x * j / 20, None, None) for j in range(1, 241)],
        )
        obs = m.extract(a, x)
        data = m.values(obs)
        self.assertEqual(data.sum(1).tolist(), [4000, 190, 198])
        rows = []
        for road in m.co.NUSCENES:
            rows.extend([dict(street=road, **dict.fromkeys(m.RULES, obs)), dict(street=road)])
        z = m.summarize(rows, 50)
        self.assertEqual(z["approaches"], 20)
        self.assertEqual(z["limits"]["20"], dict(meters=20, no_contact=1900, first_free=1980))
        self.assertEqual(z["reference"]["20"]["no_contact"]["adjusted"], 1)
        self.assertRaises(ValueError, m.compare, obs, dict(obs, strike=obs["conflict"]))

    def test_signs_and_denominators(self):
        n = np.arange(1, 11)
        b = np.repeat(n[:, None], 200, axis=1)
        result = m.paired(n, b, 3 * b, 200)
        self.assertEqual(result["p"], 2 / 64)
        self.assertEqual(result["ci"], [2, 2])
        self.assertEqual(result["streets"], [0, 0, 10])
        self.assertEqual(m.paired(n, 3 * b, b, 25)["median"], -2)
        self.assertEqual(m.holm(0.04, 0.01), [0.04, 0.02])
