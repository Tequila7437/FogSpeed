"""Synthetic outcome, manifest and pairing checks."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import cohort as c


def data(model, phase):
    for sc, kind, fg, tag, arm in c.manifest(phase):
        yield dict(
            policy=model,
            phase=phase,
            street=sc,
            kind=kind,
            fog=fg,
            seed=tag,
            arm=arm,
            outcome="timeout",
            v=[10.0] * 120,
            final_speed=10.0,
        )


class TestCommonProtocol(unittest.TestCase):
    def test_expected_attempts(self):
        sizes = dict(
            clear=21,
            fog=66,
            fix=90,
            cross=340,
            report=240,
            delay=240,
            bias=510,
            react=340,
            simple=170,
            parts=330,
            single=270,
            confirm=180,
            restoration=270,
            replicate=170,
            conventional=60,
            transfer=40,
            panda=44,
            psim=220,
            ncar=100,
            pcar=110,
        )
        rows = [r for model in c.POLICIES for p in sizes for r in data(model, p)]
        self.assertEqual(c.check(rows), sizes)
        for invalid in [rows[:-1], rows + [rows[0]], [item for item in rows if item["policy"] != "ltf"]]:
            self.assertRaises(ValueError, c.check, invalid)
        self.assertEqual(set(c.EIGHT), set(c.simulator().B9.EMPTY8))

    def test_speed(self):
        r = dict(next(data("ltf", "cross")), kind="nl", fog="S20", street="scene-0166")
        self.assertEqual(c.events(r)["fast"], 1)
        for speed, fail, clean in [(4.0, 0, 1), (0.4, 1, 0), (9.0, 1, 0)]:
            a = c.events(dict(r, v=[10.0] + [speed] * 99))
            self.assertEqual((a["failure"], a["clean"]), (fail, clean))
        stopped = c.events(dict(r, v=[10.0] * 12 + [0.2]))
        self.assertEqual((stopped["assessed"], stopped["stop"], stopped["clean"]), (0, 1, 0))
        early = c.events(dict(r, v=[10.0] * 30, outcome="off_route"))
        self.assertEqual((early["assessed"], early["fast"], early["clean"]), (0, 0, 0))
        x = dict(r, v=[4.0] * 81 + [9.0] * 60)
        self.assertEqual(c.events(x)["fast"], 0)
        self.assertEqual(c.events(dict(x, phase="fog"))["fast"], 1)

    def test_front(self):
        r = dict(
            next(data("ltf", "report")),
            signed=0.01,
            gap=0.5,
            min_signed=0.01,
            report=0,
            report_gap=10.0,
            v=[10.0, 0.2],
            final_speed=0.0,
            first_free=73,
            all_free=52,
            first_hold=70,
        )
        e = c.events(r)
        self.assertEqual(
            (e["front"], e["negative"], e["joint"], e["joint_near"]), (1, 1, 73 / 200, 73 / 200)
        )
        self.assertAlmostEqual(e["margin"], -20 / 3)
        for override in [
            dict(signed=0.0),
            dict(gap=0.49),
            dict(signed=None, gap=None),
            dict(outcome="off_route"),
            dict(outcome="collision_lead"),
        ]:
            x = dict(r, first_free=0, all_free=0, first_hold=0, **override)
            self.assertEqual(c.events(x)["front"], 0)
        self.assertEqual(c.events(dict(r, gap=21.0))["joint_near"], 0)
        self.assertEqual(c.events(dict(r, report_gap=17.0))["negative"], 0)

    def test_pairing(self):
        a = [r for r in data("uniad", "fog") if r["arm"] == "orig"]
        b = [dict(r, arm="g8", v=[2.0] * 150) for r in a[::-1]]
        res = c.paired(a, b, "fast")
        self.assertEqual((res["lower"], res["higher"], res["equal"]), (11, 0, 0))
        self.assertEqual(res["p"], 2 / 2048)
        self.assertEqual(res["change"], -1.0)
        self.assertEqual(res["intervals"][2], [-1.0, -1.0])
        self.assertEqual(c.paired(b, a, "fast")["median_change"], 1.0)
        self.assertEqual(c.paired(a, a, "fast")["p"], 1.0)
        self.assertRaises(ValueError, c.paired, a + [a[0]], b, "fast")
        self.assertRaises(ValueError, c.paired, a, b[1:], "fast")


if __name__ == "__main__":
    unittest.main()
