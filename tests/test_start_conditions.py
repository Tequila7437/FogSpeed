import unittest
import numpy as np
from fogspeed import start_conditions as sc


class TestInitialStates(unittest.TestCase):
    def test_separate(self):
        x = np.array([[-12.0, -39.0, -70.0], [-19.0, -45.0, -92.0]])
        u = np.array([[5.0, 7.0, 5.0], [6.0, 6.0, 8.0]])
        for state in sc.STATES:
            y, v = sc.initial(x, u, 5.0, state)
            if state in ("both", "spacing"):
                np.testing.assert_array_equal(y, [[-23.0, -46.0, -69.0]] * 2)
            else:
                np.testing.assert_array_equal(y, x)
            np.testing.assert_array_equal(v, np.full_like(u, 10.0) if state in ("both", "speed") else u)
            self.assertFalse(np.shares_memory(v, u))
            self.assertFalse(np.shares_memory(y, x))
        self.assertRaises(ValueError, sc.initial, x * 0, u, 5.0, "reference")
        self.assertRaises(ValueError, sc.initial, x, u, 5.0, "other")

    def test_paired(self):
        mask = lambda k: sc.encode(np.isin(np.arange(200), k))

        def events(k):
            return {"any_contact": mask(k), "by_report": mask([1]), "immediate": mask([2])}

        record = {
            "both": dict(report_time=events([0, 1, 2, 4]), start=events([1, 2, 3]), constant=mask([1, 2]))
        }
        s = sc.counts([record, {}], "both")
        self.assertEqual(
            [s[k] for k in ("pairs", "replays", "gained", "lost", "constant")], [400, 200, 2, 1, 2]
        )
        self.assertEqual([s[m]["successes"] for m in sc.METHODS], [196, 197])
        self.assertEqual(s["change"], 0.25)

    def test_bumper_times(self):
        x = np.array([[-23.0, -46.0], [-23.0, -46.0]])
        track = [
            (x, None),
            (np.array([[-5.0, -44.0], [-23.0, -29.0]]), None),
            (np.array([[-5.0, -44.0], [-23.0, -28.0]]), None),
        ]
        np.testing.assert_array_equal(sc.alert_times.first_tick(track, [0.0] * 4, 5.0), [2, 3])
