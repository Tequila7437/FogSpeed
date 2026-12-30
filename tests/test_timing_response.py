import unittest
import numpy as np
from fogspeed import timing_response as tr


class Response(unittest.TestCase):
    def test_clock(self):
        rows = [[0.5, np.nan], [1.2, 0.55], [1.2, 1.2], [np.nan, np.nan]]
        ticks = tr.first_contact(rows, 24)
        self.assertEqual(ticks.tolist(), [10, 11, 24, -1])
        image, report = tr.classify(ticks, 12)
        self.assertEqual(image.tolist(), [True, False, False, False])
        self.assertEqual(report.tolist(), [True, True, True, False])
        for bad in ([], [0], [[0.0]], [[-1.0]], [[np.inf]], [[1.25]], [[0.11]]):
            with self.assertRaises(ValueError):
                tr.first_contact(bad, 24)
        for b in (0, 25, -3):
            with self.assertRaises(ValueError):
                tr.classify(np.array([b]), 12)

    def test_stop(self):
        stop = {"report": 12, "v": np.linspace(10.0, 0.0, 13)}
        at_speed = tr.prefix(stop, True)
        braking = tr.prefix(stop, False)
        self.assertAlmostEqual(at_speed[2][-1], 12.0)
        self.assertAlmostEqual(braking[2][-1], 6.0)
        self.assertEqual(len(at_speed[0]), 25)
        self.assertEqual(stop["v"][-1], 0.0)
        for change in ({"report": None}, {"report": 17}, {"v": [8.0] * 13}, {"report": 13}):
            with self.assertRaises(ValueError):
                tr.prefix(dict(stop, **change), False)

    def test_association(self):
        r = dict.fromkeys(tr.a.ff.FIELDS, "unit")
        z = dict(r, report=12, report_time=[[5, -14, 1], [3, 0, 2], [7, 4, 2]])
        clocks = tr.reference(z, z)
        self.assertEqual(clocks[[3, 5, 7]].tolist(), [24, 10, -1])
        self.assertEqual((clocks > 0).sum(), 2)
        for change in ({"policy": "x"}, {"report": 17}, {"report_time": [[4, 0, 1], [4, -9, 2]]}):
            with self.assertRaises(ValueError):
                tr.reference(z, dict(z, **change))

    def test_response(self):
        a = np.full((1, 2), 5.0)
        p = dict(tau=np.ones_like(a), rvis=np.full_like(a, 4.0), bmax=np.full_like(a, 3.0), v0=a)
        x = np.array([[-12.0, -29.0]])
        s = tr.exposure.simulator()
        law = dict(s.C.IDM, L=4.0)
        test = s.S.leader_track([0.0, 1.0], [0.0, 0.0], horizon=3.0)
        move = s.S.leader_track([0.0, 1.0], [10.0, 10.0], horizon=3.0)

        def hit(mode, trace):
            data, pos, u = tr.exposure.alter(p, law, x, a, mode)
            out = s.D.simulate(trace, data, idm=law, x_init=pos, v_init=u)
            return tr.first_contact(out["t_crash"], 60)[0]

        self.assertEqual(hit("baseline", test), 32)
        self.assertEqual(hit("baseline", move), -1)
        self.assertEqual(hit("continuous", test), -1)
        self.assertEqual(hit("immediate", test), 43)
