import unittest
from itertools import product
import numpy as np
from fogspeed import braking_traffic as bt


class TrafficTest(unittest.TestCase):
    model = bt.co.POLICIES[0]

    def make(self):
        rows = []
        for street, fog, seed, arm in product(bt.co.NUSCENES, bt.co.STOP, "HJ", bt.ARMS):
            item = dict(
                policy=self.model, street=street, kind="st", fog=fog, seed=seed, arm=arm, report=10
            )
            if seed == "J" and arm == "realtime":
                rows.append(item)
                continue
            n = 20 if arm == "realtime" else 30
            base = np.arange(200)
            mask = ((base >= 10) & (base < 40)) if n == 30 else (base < 20)
            rows.append(
                dict(
                    item,
                    immediate=bt.encode(mask),
                    contact=bt.encode(mask & (base % 2 == 0)),
                    any=bt.encode(mask),
                )
            )
        return rows

    def test_transfer(self):
        rows = self.make()
        result = bt.compare(rows, [self.model], 100)
        self.assertEqual((result["shared"], result["added"], result["removed"]), (40, 40, 0))
        self.assertEqual((result["conflict_removed"], result["conflict_added"]), (400, 800))
        self.assertEqual(result["gained"], 6800)
        self.assertEqual(result["lost"], 0)
        self.assertEqual(result["matched"]["immediate"]["change"], 0.05)
        self.assertEqual(result["matched"]["contact"]["change"], 0.025)
        self.assertEqual(result["joint"]["change"], 0.4)
        self.assertEqual(result["joint"]["n"], 16000)
        self.assertEqual(len(result["joint"]["changes"]), 6)
        for r in rows:
            r["arm"] = "tight" if r["arm"] == "realtime" else "realtime"
        self.assertEqual(bt.compare(rows, [self.model], 100)["joint"]["change"], -0.4)

    def test_equal_and_missing(self):
        rows = self.make()
        for r in rows:
            if r["arm"] == "tight" and r["seed"] == "J":
                r["report"] = 12
        result = bt.compare(rows, [self.model], 80, same_time=True)
        self.assertEqual((result["n"], result["shared"]), (40, 40))
        self.assertEqual(result["joint"]["change"], -0.05)
        with self.assertRaises(ValueError):
            bt.compare(rows[:-1], [self.model], 80)
        with self.assertRaises(ValueError):
            bt.compare(rows + rows[:1], [self.model], 80)
        with self.assertRaises(ValueError):
            bt.decode("00")
        with self.assertRaises(ValueError):
            bt.encode(np.ones(199, dtype=bool))
        for r in rows:
            for k in bt.FIELDS:
                r.pop(k, None)
        no_stops = bt.compare(rows, [self.model], 80)
        self.assertIsNone(no_stops["matched"]["immediate"])
        self.assertEqual(no_stops["joint"]["ci"], [0.0, 0.0])
