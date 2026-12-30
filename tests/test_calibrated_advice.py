import unittest

import numpy as np

from fogspeed import calibrated_advice as cal


class TestCalibratedAdvice(unittest.TestCase):
    def test_bounded_limits(self):
        desired = np.full((200, 10), 11.0)
        desired[0, 0] = 1.0
        fp = {"v0": desired}
        for vis in (10, 20, 40):
            commands = cal.settings(fp, vis)
            np.testing.assert_array_equal(commands["wait"][0], desired)
            np.testing.assert_array_equal(commands["start"][0], commands["update"][1])
            np.testing.assert_array_equal(commands["constant"][0], commands["update"][0])
            for initial, final in commands.values():
                self.assertEqual(initial[0, 0], 1.0)
                self.assertEqual(final[0, 0], 1.0)
                self.assertTrue(np.all(initial <= desired))
                self.assertTrue(np.all(final <= desired))
            at_report = commands["update"][1][1, 1] - commands["update"][0][1, 1]
            self.assertEqual(np.sign(at_report), np.sign(vis - 20))
        np.testing.assert_array_equal(
            cal.settings(fp, 10)["update"][1], cal.settings(fp, 40)["preset"][1]
        )

    def test_stop_required(self):
        none = cal.totals([{}, {}])
        self.assertEqual(none["pairs"], 400)
        self.assertEqual(none["replays"], 0)
        self.assertIsNone(none["start"]["meters"])
        hit = np.arange(200) < 3
        stopped = {a: dict(hit=cal.early.encode(hit), meters=9.0) for a in cal.ARMS}
        result = cal.totals([{}, stopped])
        self.assertEqual(result["pairs"], 400)
        self.assertEqual(result["replays"], 200)
        self.assertEqual(result["wait"]["successes"], 197)
        self.assertEqual(result["update"]["contacts"], 3)

    def test_paired_counts(self):
        q = {"start": {"hit": "0" * 50}, "update": {"hit": "0" * 50}, "wait": {"hit": "f" * 50}}
        rows = [dict(q, street=s) for s in cal.co.NUSCENES for _ in range(24)]
        change = cal.comparisons(rows)
        self.assertEqual(change["wait"]["gain"], 48000)
        self.assertEqual(change["wait"]["loss"], 0)
        self.assertEqual(change["wait"]["interval"], [100.0, 100.0])
        self.assertEqual(change["update"]["interval"], [0.0, 0.0])
        with self.assertRaises(ValueError):
            cal.comparisons(rows[:-1])

    def test_replay_precision(self):
        reference = dict(
            policy="ltf",
            street="scene-0051",
            kind="st",
            fog="LF40",
            seed="H",
            report=52,
            start={"hit": "0" * 50, "meters": 48.08664714708373},
        )
        replica = dict(reference, start={"hit": "0" * 50, "meters": 48.086647147083745})
        cal.check_replay(reference, replica)
        for change in (
            dict(report=None),
            dict(start={"hit": "0" * 49 + "1", "meters": 48.08664714708373}),
            dict(start={"hit": "0" * 50, "meters": 48.0866471470841}),
            dict(start={"hit": "0" * 50, "meters": float("nan")}),
        ):
            with self.assertRaises(ValueError):
                cal.check_replay(reference, dict(replica, **change))
        with self.assertRaises(ValueError):
            cal.check_replay(reference, {k: v for k, v in replica.items() if k != "start"})

    def test_unexpected_fog(self):
        q = dict(
            policy="ltf",
            street="scene-0051",
            kind="st",
            arm="tight",
            phase="delay",
            fog="S10",
            seed="J",
            report=None,
        )
        with self.assertRaises(ValueError):
            cal.replay(q)


if __name__ == "__main__":
    unittest.main()
