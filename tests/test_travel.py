import numpy as np
import unittest
from fogspeed import travel as tv


class TravelTest(unittest.TestCase):
    def test_progress_and_contact(self):
        v = np.arange(1, 11)[None, :] + np.zeros((200, 10))
        x = np.arange(2000).reshape(200, 10) * 0.5
        events = np.full((200, 10), np.nan)
        events[9, 3] = 8.05
        events[9, 5] = 8.0
        events[100, 1] = 12.0
        state = dict(
            t_crash=events,
            collided=np.isfinite(events),
            traj=[(i / 20.0, x + v * (i / 20.0), None, None) for i in range(1, 241)],
        )
        y = tv.extract(state, x)
        self.assertEqual(y["first"][9], 160)
        self.assertEqual(y["first"][100], 240)
        self.assertEqual(y["first"].count(-1), 198)
        self.assertTrue(np.all(np.array(y["8"]) == 44.0))
        state["traj"] = state["traj"][1:]
        with self.assertRaises(ValueError):
            tv.extract(state, x)

    def test_pairs(self):
        ref = tv.co.POLICIES[0]
        make = lambda t, d: dict(first=[t] * 200, **{str(s): [d * s] * 200 for s in tv.SECONDS})
        items = {}
        for j in range(2):
            key = (ref, "st", tv.co.NUSCENES[j], "S20", "H", "tight")
            items[key] = dict(last=180)
            if j == 0:
                items[key].update(fixed=make(160, 4.0), ten=make(181, 3.0))
        a = tv.collect(items, [ref], draws=50)
        b = tv.collect(dict(reversed(list(items.items()))), [ref], draws=50)
        self.assertEqual(a, b)
        self.assertEqual(a["clear"]["4"]["counts"], [200, 200])
        self.assertEqual(a["clear"]["recorded"]["difference"], 0.5)
        self.assertEqual(a["clear"]["120"]["difference"], 0.0)
        self.assertEqual(a["distance"]["8"]["difference"], -8.0)
        self.assertEqual(a["clear"]["8"]["difference"], 0.5)
        self.assertEqual(a["distance"]["8"]["ci"], [-8.0, -8.0])
        self.assertIsNone(tv.collect(items, [ref], v=40)["distance"]["8"])

    def test_weather_balance(self):
        def row(y):
            return {"qualifying": 1, "distance": {"8": {"averages": [10.0, y]}}}

        cells = {10: row(5), 20: row(8), 40: row(15)}
        self.assertEqual(tv.standardize(cells)["averages"], [10.0, 9.0])
        cells[20]["qualifying"] = 0
        self.assertIsNone(tv.standardize(cells))
