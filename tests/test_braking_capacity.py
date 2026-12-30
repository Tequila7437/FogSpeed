"""Event order, paired denominators and records for follower braking tests."""

import copy
import unittest
import numpy as np
from fogspeed import braking_capacity as b


def empty():
    return dict(hit=[0] * 200, strong=[-1] * 200, moving="0" * 50, first="0" * 50)


def scenario():
    return {a: {t: empty() for t in ("start", "wait")} for a in ("drawn", "common")}


class BrakingCapacityTest(unittest.TestCase):
    def test_contact_step_and_stationary_command(self):
        rec = b.Events()
        vel = np.ones((200, 10))
        acc = np.zeros_like(vel)
        hit = np.zeros_like(vel, dtype=bool)
        vel[3, 4] = 0
        acc[2, 1] = -3.4
        acc[3, 4] = -3.5
        acc[1, 6] = -5.0
        hit[:2, 6] = True
        rec(0, vel, acc, hit)
        self.assertEqual(rec.hit[:4].tolist(), [1, 1, 0, 0])
        self.assertEqual(rec.strong[:4].tolist(), [-1, 0, -1, 0])
        self.assertEqual(rec.moving[:4].tolist(), [False, True, False, False])
        rec(1, vel, np.full_like(vel, -4.0), hit)
        self.assertEqual(rec.strong[:4].tolist(), [-1, 0, 1, 0])
        self.assertFalse(rec.moving[0])
        with self.assertRaises(ValueError):
            rec(1, vel, acc, hit)
        with self.assertRaises(ValueError):
            rec.as_dict(rec.hit > 0, hit[:, 0])

    def test_invalid_time(self):
        r = empty()
        r["hit"][8] = 2400
        r["strong"][8] = 2399
        b.arrays(r)
        for field, value in (
            ("hit", 2401),
            ("hit", -1),
            ("strong", 2400),
            ("strong", -2),
            ("hit", 2399),
            ("hit", 1.25),
        ):
            q = copy.deepcopy(r)
            q[field][8] = value
            with self.assertRaises(ValueError):
                b.arrays(q)
        r["moving"] = "8" + "0" * 49
        with self.assertRaises(ValueError):
            b.arrays(r)
        with self.assertRaises(ValueError):
            b.arrays({**empty(), "hit": [0] * 201})

    def test_failures_remain_in_overall_denominator(self):
        r = dict(report=1, **scenario())
        for a in b.ARMS:
            r[a]["wait"]["hit"][:3] = [1, 2, 3]
            r[a]["start"]["hit"][9] = 2
        q = b.compare([r, {"report": None}])
        self.assertEqual((q["replays"], q["pairs"]), (200, 400))
        for a in b.ARMS:
            self.assertEqual(q[a]["wait"]["by_report"], 2)
            self.assertEqual(q[a]["wait"]["successes"], 197)
            self.assertEqual((q[a]["gained"], q[a]["lost"]), (3, 1))
        self.assertEqual(b.compare([{}])["drawn"]["start"]["successes"], 0)

    def test_common_limit_cannot_change_an_unaffected_approach(self):
        example = dict(
            policy="a",
            street="b",
            fog="S10",
            seed="c",
            report=None,
            signed=1.0,
            outcome="stopped",
            gap=0.5,
        )
        keys = {k: example[k] for k in b.early_estimate.FIELDS}
        ref = dict(group="realtime", **keys)
        for t in b.TIMINGS:
            ref[t] = dict(hit="0" * 50, first="0" * 50, by_report=None)
        r = dict(group="realtime", **keys, **scenario())
        b.validate(r, example, ref)
        r["common"]["wait"]["hit"][8] = 1
        with self.assertRaises(ValueError):
            b.validate(r, example, ref)
        r["drawn"]["wait"]["strong"][8] = 1
        with self.assertRaises(ValueError):
            b.validate(r, example, ref)
        r["drawn"]["wait"]["strong"][8] = 0
        b.validate(r, example, ref)
        r["common"]["wait"]["strong"][8] = 0
        with self.assertRaises(ValueError):
            b.validate(r, example, ref)

    def test_missing_conditions(self):
        with self.assertRaises(ValueError):
            b.report([])
        with self.assertRaises(ValueError):
            b.paired([])


if __name__ == "__main__":
    unittest.main()
