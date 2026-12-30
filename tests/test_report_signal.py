"""A fixed speed change can use report time but not current visibility."""

import unittest

import numpy as np

from fogspeed import report_signal as s


class TestPresetSpeeds(unittest.TestCase):
    def test_candidates(self):
        self.assertEqual(len(s.CHANGES), 42)
        self.assertEqual(len(set(s.OPTIONS)), 56)
        self.assertEqual(len(s.OPTIONS), 56)
        self.assertNotIn("ten", s.OPTIONS)
        for name in s.FINAL:
            self.assertNotIn(f"{name}_to_{name}", s.OPTIONS)
            self.assertIn(f"wait_to_{name}", s.OPTIONS)
            self.assertIn(name, s.OPTIONS)
        self.assertIn("20_to_10", s.OPTIONS)

    def test_effect_of_an_unsuccessful_approach(self):
        sample = np.ones((200, 57, 2))
        sample[:, 0, 0] = 0.3
        sample[:, 1:, 1] = 0
        sample[:, -1, 0] = 0.65
        sample[::2, -1, 1] = 1
        one = dict(street="segment")
        res = s.contrast([(one, (sample, sample[0, :, 0])), (one, None)])
        self.assertEqual(res["pairs"], 400)
        self.assertEqual(res["replays"], 200)
        self.assertEqual(res["values"]["ten"]["successes"], 100)
        self.assertEqual(res["values"]["ten"]["success_percent"], 25.0)
        self.assertAlmostEqual(res["values"]["ten"]["meters"], 0.65)
        self.assertAlmostEqual(res["all"]["difference"], 0.0)
        self.assertAlmostEqual(res["at_four"]["difference"], 0.0)
        self.assertAlmostEqual(res["at_success"]["difference"], 0.0)
        self.assertEqual(s.contrast([(one, None)]), {"pairs": 200, "replays": 0})

    def test_record_guards(self):
        fields = dict(
            policy="driver", kind="st", street="A", fog="S20", seed="H", arm="layer", report=None
        )
        prior = dict(fields, source=s.DATASETS[0])
        row = dict(prior, after="10")
        fields["outcome"] = "off_route"
        s.check(row, fields, prior, None)
        for bad in (
            dict(row, after="unknown"),
            dict(row, report=10),
            dict(row, wait={}),
            dict(row, source=s.DATASETS[1]),
        ):
            with self.assertRaises(ValueError):
                s.check(bad, fields, prior, None)
        with self.assertRaises(ValueError):
            s.check(row, fields, dict(prior, wait={}), None)


if __name__ == "__main__":
    unittest.main()
