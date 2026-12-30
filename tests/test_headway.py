"""Direction, time quantiles, missing approaches and truncated masks."""

from pathlib import Path
import math
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import headway as h


class Headway(unittest.TestCase):
    def test_quantiles(self):
        self.assertEqual(h.median("reference"), 2.13)
        for pct in ("14", "33", "42"):
            z = math.log((2.0 - 2.0 / 6.642) / h.median(pct)) / 0.676
            self.assertAlmostEqual(0.5 * (1 + math.erf(z / math.sqrt(2))), int(pct) / 100)
        self.assertLess(h.median("42"), 2.13)
        self.assertLess(2.13, h.median("33"))
        with self.assertRaises(ValueError):
            h.median("0")

    def test_denominator(self):
        event = {k: None for k in h.KEYS}

        def cell(mask, early):
            return dict(any_contact=f"{mask:050x}", by_report=f"{early:050x}", immediate="0" * 50)

        ok = dict(event, start=cell(1, 0), report_time=cell(7, 3))
        self.assertEqual(
            h.count([event, ok]),
            dict(
                pairs=400, qualifying=1, at_start=199, at_report=197, by_report_early=0, by_report_wait=2
            ),
        )
        for r in [
            dict(ok, start=cell(1, 2)),
            dict(event, start=cell(1, 1)),
            dict(ok, start=cell(1 << 200, 0)),
        ]:
            with self.assertRaises(ValueError):
                h.count([r])
        print("PASS fixed denominator, controls, timing and truncated platoon data")


if __name__ == "__main__":
    unittest.main()
