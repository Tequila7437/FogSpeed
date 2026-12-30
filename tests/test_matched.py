"""Street pairing, adjustment and equal policy coverage."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import cohort as co
from fogspeed import matched as ma


def scenario(phases):
    for model in co.POLICIES:
        for phase in phases:
            for street, kind, fog, seed, arm in co.manifest(phase):
                good = arm == "g8"
                r = dict(
                    policy=model,
                    phase=phase,
                    street=street,
                    kind=kind,
                    fog=fog,
                    seed=seed,
                    arm=arm,
                    final_speed=0.0,
                    v=[3.0 if good else 10.0] * 64,
                    outcome="timeout",
                )
                if kind == "st":
                    r.update(
                        report=None,
                        report_gap=None,
                        min_signed=1.0 if good else -1.0,
                        gap=1.0 if good else None,
                        signed=1.0 if good else None,
                        outcome="stopped" if good else "collision_lead",
                        first_free=160 if good else 0,
                        all_free=80 if good else 0,
                        first_hold=120 if good else 0,
                    )
                    if good:
                        r["v"] = r["v"] + [0.1]
                elif street in co.EIGHT + co.PANDASET and fog.endswith("20"):
                    r["followers"] = dict(
                        hold=0 if good else 800, leave=0, brake=400, full=600 if good else 400
                    )
                yield r


class Tests(unittest.TestCase):
    def test_adjust(self):
        a = {"a": 0.004, "b": 0.015, "c": 0.008, "d": 0.2, "e": 0.002}
        self.assertEqual(ma.holm(a), dict(a=0.016, b=0.03, c=0.024, d=0.2, e=0.01))
        for p in ma.holm(dict(a=0.19, b=0.2, c=0.2)).values():
            self.assertAlmostEqual(p, 0.57)
        self.assertRaises(ValueError, ma.holm, {"a": float("nan")})

    def test_common(self):
        x = list(scenario(["cross", "report"]))
        t = ma.compare(x[::-1], draws=24)
        v = t["joint"]["ltf"]
        self.assertAlmostEqual(v["alternative"], 0.8)
        self.assertEqual((v["higher"], v["attempts"], v["adjusted_p"]), (10, 80, 8 / 1024))
        self.assertEqual(t["collision"]["drivor"]["change"], -1.0)
        self.assertEqual(t["failure"]["uniad"]["lower"], 9)
        self.assertAlmostEqual(t["sensitivity"]["ltf/late1"]["joint"]["change"], -0.8)
        self.assertRaises(ValueError, ma.compare, x[:-1])
        self.assertRaises(ValueError, ma.compare, x + x[:1])
        self.assertRaises(ValueError, ma.compare, [r for r in x if r["policy"] != "drivor"])
        self.assertRaises(ValueError, ma.contrast, x, "joint")

    def test_platoons(self):
        rows = list(scenario(["panda", "transfer", "fog", "conventional"]))
        b = ma.compare(rows, draws=50)["followers"]
        self.assertEqual(len(b["hold"]), 8)
        h = b["hold"]["drivor/S20"]
        self.assertEqual((h["attempts"], h["streets"], h["lower"]), (19, 19, 19))
        self.assertAlmostEqual(h["change"], -0.4)
        self.assertEqual(h["adjusted_p"], 16 / (2**19))
        self.assertEqual(b["brake"]["ltf/LF20"]["change"], 0.0)
        self.assertAlmostEqual(b["full"]["drivor/S20"]["change"], 0.1)
        next(r for r in rows if "followers" in r)["followers"]["hold"] = 2001
        self.assertRaises(ValueError, ma.compare, rows)


if __name__ == "__main__":
    unittest.main()
