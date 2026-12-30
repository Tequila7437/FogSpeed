"""Known effects and exact block swaps for the steering by speed comparison."""

from itertools import product
import unittest
from fogspeed import steering_speed as ss


def case(key):
    sc, kind, fog, seed, arm = key
    r = dict(
        policy="ltf",
        street=sc,
        kind=kind,
        fog=fog,
        seed=seed,
        arm=arm,
        phase=ss.steering.phase_for(sc, kind),
        outcome="timeout",
        v=[10.0] + [4.0] * 159,
        final_speed=4.0,
    )
    if kind == "st":
        free = {"orig": 20, "g8": 40, "path": 40, "turn": 100}[arm]
        r.update(
            outcome="stopped",
            signed=1.0,
            min_signed=1.0,
            gap=1.0,
            report=None,
            report_gap=None,
            first_free=free,
            all_free=0,
            first_hold=free,
            final_speed=0.0,
        )
    elif sc in ss.co.EIGHT + ss.co.PANDASET:
        count = {"orig": 200, "g8": 600, "path": 400, "turn": 200}[arm]
        r.update(followers=dict(hold=count, brake=count, full=count, leave=0))
    return r


class SteeringControl(unittest.TestCase):
    def setUp(self):
        self.extra = [case(t) for t in ss.entries()]
        self.layer = [case(t) for t in ss.entries(("g8", "turn"))]

    def test_complete(self):
        both = ss.combine(self.layer, self.extra, ["ltf"])
        self.assertEqual(len(both), 168)
        self.assertEqual(sum("followers" in r for r in both), 76)
        with self.assertRaises(ValueError):
            ss.combine(self.layer, self.extra[:-1], ["ltf"])
        with self.assertRaises(ValueError):
            ss.combine(self.layer, self.extra[:-1] + self.extra[:1], ["ltf"])
        for field, value in (("report", 0), ("first_free", 201), ("phase", "cross")):
            r = next(r for r in self.extra if r["kind"] == "st")
            old = r[field]
            r[field] = value
            with self.assertRaises(ValueError):
                ss.combine(self.layer, self.extra, ["ltf"])
            r[field] = old

    def test_direction(self):
        result = ss.compare(self.layer, self.extra, ["ltf"], draws=100)["ltf"]
        for key, metric, native, shared, total in [
            ("traffic", "rear_hold", 0.2, -0.1, 19),
            ("st", "joint", 0.1, 0.3, 21),
        ]:
            row = result[key]["contrasts"][metric]
            self.assertEqual(row["shared"]["streets"], total)
            self.assertAlmostEqual(row["native"]["change"], native)
            self.assertAlmostEqual(row["shared"]["change"], shared)
            self.assertAlmostEqual(row["interaction"]["change"], shared - native)
            self.assertAlmostEqual(row["interaction"]["ci"][0], shared - native)
            self.assertGreaterEqual(row["shared"]["holm"], row["shared"]["permutation"])
            self.assertEqual(row["shared"]["permutation"], 2 / 2 ** row["shared"]["blocks"]["n"])

    def test_grouping(self):
        x = {"scene-0166": 0.2, "scene-0254": -0.1, "scene-0167": 0.05, "021": -0.1, "028": 0.2}
        weights = [3, -2, 4]
        exact = (
            sum(abs(sum(a * b for a, b in zip(v, weights))) >= 5 for v in product([-1, 1], repeat=3)) / 8
        )
        self.assertEqual(ss.exchange(x, 200), exact)
        self.assertEqual(ss.exchange({"021": 0.0}, 200), 1.0)
        with self.assertRaises(ValueError):
            ss.exchange({"021": 0.0001}, 200)


if __name__ == "__main__":
    unittest.main()
