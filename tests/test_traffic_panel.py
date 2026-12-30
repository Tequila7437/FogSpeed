"""Check traffic denominators, missing streets and duplicates."""

from unittest import TestCase
from visuals.traffic_panel import panel, co, LABELS


class TrafficView(TestCase):
    def test_invented_approaches(self):
        rows = []
        for phase, arm, _ in LABELS:
            for street, kind, fg, seed, match in co.manifest(phase):
                if kind != "st" or match != arm:
                    continue
                hit = seed == "J"
                r = dict(
                    phase=phase,
                    policy="ltf",
                    street=street,
                    kind=kind,
                    fog=fg,
                    seed=seed,
                    arm=arm,
                    outcome="collision_lead" if hit else "stopped",
                    gap=None if hit else 1.0,
                    signed=None if hit else 0.9,
                    min_signed=0.9,
                    first_free=0 if hit else 120,
                    first_hold=0 if hit else 80,
                    all_free=0,
                    report=None,
                    report_gap=None,
                )
                rows.append(r)
        out = panel(rows, ["ltf"])["LTF"]
        self.assertEqual(out["After 3 s"]["all"], [4800, 3200, 0, 8000, 0])
        self.assertEqual(out["Immediate"]["LF20"], [1200, 800, 0, 2000, 0])
        self.assertRaises(ValueError, panel, rows[:-1], ["ltf"])
        self.assertRaises(ValueError, panel, rows + rows[:1], ["ltf"])
