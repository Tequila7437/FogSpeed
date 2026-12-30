from pathlib import Path
import sys, unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import distance as d


class Times(unittest.TestCase):
    def test_classes(self):
        x = dict(
            kind="st",
            arm="late2",
            report=27,
            v=[6.0] * 28,
            outcome="collision_lead",
            arrival_gap=6.0,
            report_gap=6.0,
        )
        self.assertEqual(d.score(x), (0.0, 0.0, "nonnegative"))
        self.assertEqual(d.score(dict(x, report_gap=5.0)), (0.0, -1.0, "report"))
        self.assertEqual(d.score(dict(x, arrival_gap=4.0)), (-2.0, 0.0, "receipt"))
        self.assertEqual(d.score(dict(x, report=None)), (0.0, None, "no_report"))
        self.assertEqual(
            d.score(dict(x, report=None, v=[6.0] * 20, arrival_gap=None)), (None, None, "no_report")
        )
        self.assertEqual(d.score(dict(x, outcome="off_route", report_gap=5.0)), (0.0, -1.0, "no_hit"))
        self.assertRaises(ValueError, d.score, dict(x, report=19))
        self.assertRaises(ValueError, d.score, dict(x, report=28))
        self.assertRaises(ValueError, d.score, dict(x, arrival_gap=-1.0))
        self.assertRaises(ValueError, d.summarize, [dict(x, phase="report", policy="ltf")])

    def test_counts(self):
        data = [
            dict(
                kind="st",
                arm="late2",
                report=21,
                v=[6.0] * 22,
                outcome="collision_lead" if f == "S10" else "timeout",
                policy="ltf",
                street=s,
                phase="report",
                fog=f,
                seed=k,
                arrival_gap=6.0,
                report_gap=5.0,
            )
            for s in d.cohort.NUSCENES
            for f in d.cohort.STOP
            for k in "HJ"
        ]
        self.assertEqual(d.summarize(data)["late2"]["counts"], {"no_hit": 60, "report": 20})
        self.assertRaises(ValueError, d.summarize, data[:-1] + data[:1])


if __name__ == "__main__":
    unittest.main()
