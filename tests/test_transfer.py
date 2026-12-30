"""PandaSet speed and lateral outcomes are allowed to overlap."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import cohort as co
from visuals.transfer import counts


def drives():
    return [
        dict(
            policy=m,
            phase="fog",
            street=s,
            kind=k,
            fog=f,
            seed=t,
            arm=a,
            outcome="timeout",
            v=[1.0] * 100,
        )
        for m in co.POLICIES
        for s, k, f, t, a in co.manifest("fog")
    ]


class Transfer(unittest.TestCase):
    def test_overlapping_outcomes(self):
        rows = drives()
        subset = [r for r in rows if r["arm"] == "orig" and r["policy"] == "ltf"]
        subset[0].update(v=[0.25] * 70, outcome="collision_background")
        subset[1].update(v=[1.0] * 20, outcome="off_route")
        subset[2].update(v=[1.0] * 81 + [18.0] * 19)
        out = counts(rows)
        self.assertEqual(out["ltf", "orig"], [2, 2, 30])
        self.assertEqual(out["ltf", "g8"], [0, 0, 33])

    def test_steering(self):
        rows = drives()
        extra = [
            dict(
                r,
                arm="turn",
                v=[10.0] + [2.0] * 99,
                final_speed=2.0,
                followers=dict.fromkeys(("hold", "brake", "leave", "full"), 1),
            )
            for r in rows
            if r["arm"] == "g8"
        ]
        extra[0]["outcome"] = "off_route"
        out = counts(rows, extra)
        self.assertEqual(out[extra[0]["policy"], "turn"], [0, 1, 32])
        self.assertRaises(ValueError, counts, rows, extra[1:])
        self.assertEqual(len(out), 12)

    def test_pairing(self):
        rows = drives()
        self.assertRaises(ValueError, counts, rows[:-1])
        self.assertRaises(ValueError, counts, rows + [rows[0]])


if __name__ == "__main__":
    unittest.main()
