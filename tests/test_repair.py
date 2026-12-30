"""Pair the same 33 PandaSet approaches and check the direction of recovery."""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import repair as r


def fixture():
    for m in r.co.POLICIES:
        for s, k, f, z, unused in r.entries():
            for arm in r.ARMS:
                fail = (arm == "g8" and f != "S40") or (arm == "turn" and f == "S40")
                speed = 2.0 if arm == "turn" and f == "S20" else 6.0
                row = dict(
                    policy=m,
                    street=s,
                    phase="fog",
                    kind=k,
                    fog=f,
                    seed=z,
                    arm=arm,
                    outcome="off_route" if fail else "timeout",
                    v=[10.0] + [speed] * (80 if fail else 159),
                    final_speed=speed,
                )
                if f == "S20":
                    row["followers"] = dict.fromkeys(
                        ("hold", "leave", "brake", "full"), (12 if arm == "turn" else 28)
                    )
                yield row


class Repair(unittest.TestCase):
    def test_distance_and_missing_window(self):
        def make(arm, length, speed, outcome="timeout"):
            return dict(
                arm=arm,
                policy="ltf",
                street="021",
                kind="nl",
                phase="psim",
                fog="S20",
                seed="F",
                outcome=outcome,
                v=[10.0] + [speed] * (length - 1),
                final_speed=speed,
            )

        exit0 = make("g8", 80, 6.0, "off_route")
        early = make("orig", 80, 6.0, "off_route")
        stop = make("orig", 71, 0.1, "stopped")
        stable = make("orig", 120, 5.0)
        forced = make("g8", 120, 5.0)
        pairs = [
            dict(orig=stop, g8=exit0),
            dict(orig=early, g8=forced),
            dict(orig=stable, g8=exit0),
            dict(orig=make("orig", 81, 6.0), g8=forced),
        ]
        got = r.pair_counts(pairs)
        self.assertEqual((got["new"], got["removed"], got["farther"]), (2, 1, 1))
        self.assertEqual((got["after_stop"], got["farther_after_stop"]), (1, 1))
        self.assertEqual((got["passes_lost"], got["passes_gained"], got["lost_lateral"]), (1, 2, 1))
        self.assertEqual((got["both_on_road"], got["failure_before"], got["failure_after"]), (1, 1, 0))
        self.assertEqual((got["lower_original"], got["upper_layer"]), (2, 2))
        self.assertEqual(
            r.pair_counts([dict(orig=stable, g8=dict(exit0, v=[10.0] + [5.0] * 79))])["upper_layer"], 1
        )
        for bad in ([stop], [stop, stop], [dict(stop, policy="unknown")]):
            with self.assertRaises(ValueError):
                r.lateral_pairs(bad)
        print("PASS longer and shorter paths, paired exits, incomplete speed windows and missing arms")

    def test_changes(self):
        rows = list(fixture())
        base = [q for q in rows if q["arm"] != "turn"]
        extra = [q for q in rows if q["arm"] == "turn"]
        result = r.compare(base, extra[::-1], draws=100)
        self.assertAlmostEqual(r.distance(dict(v=[10.0, 8.0, 6.0], final_speed=4.0)), 1.8)
        for q in result.values():
            self.assertEqual(q["changes"]["original_to_layer"], 22)
            self.assertEqual(q["changes"]["recovered"], 22)
            self.assertEqual(q["changes"]["reached"], 11)
            self.assertEqual(q["changes"]["shorter"], 11)
            self.assertEqual(q["changes"]["new"], 11)
            d = q["contrasts"]["lateral"]
            self.assertAlmostEqual(d["change"], -1 / 3)
            self.assertAlmostEqual(d["permutation"], 2 / 2048)
            self.assertAlmostEqual(d["adjusted"], 8 / 2048)
            self.assertAlmostEqual(q["followers"]["hold"]["change"], -16 / 2000)
        with self.assertRaises(ValueError):
            r.check(base, extra[:-1])
        with self.assertRaises(ValueError):
            r.check(base, extra + extra[:1])
        with self.assertRaises(ValueError):
            r.check(base[1:], extra)


if __name__ == "__main__":
    unittest.main()
