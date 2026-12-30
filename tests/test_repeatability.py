"""Tests of the original numerical check and of categorical outcome comparisons."""

import copy
import unittest

from fogspeed import repeatability as r


def sample():
    return dict(
        policy="uniad",
        phase="transfer",
        street="scene-0051",
        kind="nl",
        fog="LF20",
        seed="R68",
        arm="orig",
        v=[10.0] * 40 + [4.0] * 45,
        final_speed=4.0,
        outcome="timeout",
        followers={"hold": 2, "brake": 2, "leave": 1, "full": 2},
    )


def exact():
    return dict.fromkeys(r.DIFFERENCES, 0.0)


class Repeatability(unittest.TestCase):
    def test_repeat_key_alignment(self):
        a = sample()
        b = copy.deepcopy(a)
        rec = dict(drive=b, difference=exact())
        result = r.match_additional([a], [rec])
        self.assertEqual(result["checks"]["runs"], 1)
        self.assertEqual(result["checks"]["any_disagreement"], 0)
        with self.assertRaises(ValueError):
            r.match_additional([a, a], [rec, rec])
        with self.assertRaises(ValueError):
            r.match_additional([a], [])
        b["seed"] = "J"
        with self.assertRaises(ValueError):
            r.match_additional([a], [rec])

    def test_changed_speed_must_match_trace(self):
        a = sample()
        b = copy.deepcopy(a)
        b["v"][-1] = 0.0
        rec = dict(drive=b, difference=exact())
        with self.assertRaises(ValueError):
            r.match_additional([a], [rec])
        rec["difference"]["speed"] = 4.0
        result = r.match_additional([a], [rec])
        self.assertEqual(result["checks"]["changed_stop"], 1)
        self.assertEqual(result["checks"]["any_disagreement"], 1)

    def test_boundaries(self):
        self.assertTrue(r.numerical(exact()))
        for k, x in (("plan", 0.001), ("through_step_4", 1e-6), ("through_step_10", 1e-3)):
            self.assertFalse(r.numerical({**exact(), k: x}))
            self.assertRaises(ValueError, r.numerical, {**exact(), k: -1})
            self.assertRaises(ValueError, r.numerical, {**exact(), k: float("nan")})
        self.assertRaises(ValueError, r.numerical, {**exact(), "initial_acceleration": 0.2})
        self.assertRaises(ValueError, r.numerical, {})

    def test_events(self):
        original = sample()
        repeat = copy.deepcopy(original)
        z = r.count(original, repeat, exact())
        self.assertEqual(z["first_clean"], 1)
        self.assertEqual(z["any_disagreement"], 0)
        repeat["outcome"] = "off_route"
        z = r.count(original, repeat, exact())
        self.assertEqual(z["changed_lateral"], 1)
        self.assertEqual(z["changed_clean"], 1)
        self.assertEqual(z["any_disagreement"], 1)
        self.assertEqual(z["traffic_disagreement"], 0)
        repeat["followers"]["hold"] = 0
        z = r.count(original, repeat, exact())
        self.assertEqual(z["traffic_disagreement"], 1)
        self.assertEqual(z["first_rear_hold"], 2)
        self.assertEqual(z["repeat_rear_hold"], 0)

    def test_second_control(self):
        first = []
        for s in r.co.PANDASET:
            for fog in ("S10", "S20", "S40"):
                v = dict(sample(), street=s, fog=fog, phase="fog", seed="A", arm="g8")
                if fog != "S20":
                    del v["followers"]
                first.append(v)
        second = [dict(drive=copy.deepcopy(x), difference=exact()) for x in first]
        z = r.conventional(first, second)
        self.assertEqual(z["checks"]["runs"], 33)
        self.assertEqual(z["checks"]["any_disagreement"], 0)
        self.assertEqual(z["distance_m"][0], z["distance_m"][1])
        self.assertRaises(ValueError, r.conventional, first, second[:-1])
        self.assertRaises(ValueError, r.conventional, first, second[1:] + [second[1]])
        second[0]["drive"]["outcome"] = "off_route"
        self.assertEqual(r.conventional(first, second)["checks"]["changed_lateral"], 1)
        second[0]["drive"]["policy"] = "drivor"
        self.assertRaises(ValueError, r.conventional, first, second)

    def test_mismatch_and_missing(self):
        left = sample()
        self.assertRaises(ValueError, r.verify, [left])
        self.assertRaises(ValueError, r.verify, [dict(left, policy="ltf")])
        self.assertRaises(ValueError, r.count, left, dict(left, fog="LF40"), exact())
        self.assertRaises(ValueError, r.count, left, dict(left, followers={}), exact())
        right = copy.deepcopy(left)
        right["v"][-1] = 0.0
        self.assertRaises(ValueError, r.count, left, right, exact())
        z = r.count(left, right, dict(exact(), speed=4.0))
        self.assertEqual(z["changed_stop"], 1)
        self.assertEqual(z["early_mismatch"], 0)


if __name__ == "__main__":
    unittest.main()
