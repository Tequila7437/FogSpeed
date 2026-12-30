"""Check lost stops, recovered stops, new conflicts and group denominators."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import steering_brake as sb


def fixture():
    base = []
    extra = []
    for m in sb.co.POLICIES:
        for key in sb.entries():
            street, kind, fog, seed, _ = key
            for a in ("orig", "g8", "turn"):
                outcome = "stopped"
                if a == "g8" and seed == "H":
                    outcome = "off_route"
                if a == "orig" and seed == "J":
                    outcome = "collision_lead"
                success = 100 if outcome == "stopped" else 0
                row = dict(
                    policy=m,
                    street=street,
                    kind=kind,
                    fog=fog,
                    seed=seed,
                    arm=a,
                    outcome=outcome,
                    phase="cross",
                    v=[10.0, 0.0],
                    final_speed=0.0,
                    gap=4.0,
                    signed=3.0,
                    min_signed=3.0,
                    report=None,
                    report_gap=None,
                    first_free=success,
                    all_free=success,
                    first_hold=success,
                )
                (extra if a == "turn" else base).append(row)
    return base, extra


class Tests(unittest.TestCase):
    def test_sign(self):
        base, new = fixture()
        z = sb.compare(base[::-1], new, draws=40)
        for data in z.values():
            effects = data["contrasts"]
            t = data["transitions"]
            self.assertEqual(t["recovered"], 40)
            self.assertEqual(t["kept_stops"], 40)
            self.assertEqual(t["lost"], 0)
            self.assertEqual(effects["joint"]["change"], 0.25)
            self.assertEqual(effects["lateral"]["change"], -0.5)
            self.assertEqual(effects["lateral"]["permutation"], 2 / 64)
            self.assertEqual(effects["lateral"]["adjusted"], 0.125)
        for v in (new[:-1], new[1:] + [new[-1]], [dict(new[0], v=[8.0])] + new[1:]):
            with self.assertRaises(ValueError):
                sb.compare(base, v, draws=5)

    def test_losses(self):
        base, new = fixture()
        for r in new:
            r.update(outcome="collision_lead", first_free=0, first_hold=0, all_free=0)
        t = sb.compare(base, new, draws=10)["uniad"]["transitions"]
        self.assertEqual((t["lost"], t["new_hits"], t["recovered"]), (40, 80, 0))


if __name__ == "__main__":
    unittest.main()
