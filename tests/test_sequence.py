import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed.sequence import categories, change, simulator


class Timing(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(
            categories([-1, 0, 1, 19, 20, 21, 30, 31], 10, 15).tolist(), [5, 0, 1, 1, 2, 2, 2, 3]
        )
        self.assertEqual(categories([-1, 0, 2, 18, 19], None, 9).tolist(), [5, 0, 4, 4, 3])
        with self.assertRaises(ValueError):
            categories([4], 5, 4)

    def test_transitions(self):
        def event(i):
            return dict(tag=np.full(200, i, dtype=int), impact=np.zeros(200, bool))

        a = {1: event(5), 2: event(2), 3: event(5), 4: event(5)}
        b = {1: event(1), 2: event(5), 3: None, 4: event(3)}
        v = change(a, b)
        self.assertEqual(v["difference"], -400)
        self.assertEqual(v["shared_difference"], -200)
        self.assertEqual(v["lost"]["before_report"], 200)
        self.assertEqual(v["lost"]["after_record"], 200)
        self.assertEqual(v["gained"]["from_report"], 200)
        with self.assertRaises(ValueError):
            change(a, {1: event(5)})

    def test_physical_conditions(self):
        sim = simulator()
        cfg = dict(sim.C.IDM)
        speeds = np.array([[2.0], [2.0], [3.0], [14.0], [5.0], [1.0]])
        gaps = np.array([[3.0], [2.9], [9.0], [28.0], [0.0], [20.0]])
        test = np.arange(0, 0.151, 0.05)
        track = (test, np.zeros(4), np.zeros(4), np.ones(4, bool))
        ones = np.ones_like(speeds)
        fp = dict(v0=speeds.copy(), bmax=ones * 4.0, tau=ones * 1.0, rvis=ones * 0.0001)
        params = dict(idm=cfg, x_init=-gaps - cfg["L"], v_init=speeds.copy(), dt=0.05)
        a = sim.D.simulate(track, fp, **params)
        b = sim.D.simulate(track, fp, record_first=True, **params)
        for key in ("conflict", "impact", "t_crash", "max_drac", "min_ttc", "collided"):
            np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_array_equal(b["first_tick"], [1, 0, -1, 0, 1, -1])


if __name__ == "__main__":
    unittest.main()
