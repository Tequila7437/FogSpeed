import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import ramp as r


class Attribution(unittest.TestCase):
    def test_categories(self):
        self.assertIsNone(r.segment(20, 1.0, [10.0] * 40))
        self.assertEqual(r.segment(20, 1.0, [10.0] * 40 + [1.0])["category"], "within")
        self.assertEqual(r.segment(20, 1.0, [10.0] * 41)["category"], "slowdown")
        self.assertEqual(r.segment(40, 1.0, [10.0] * 81)["category"], "residual")
        self.assertEqual(r.segment(40, 1.6, [10.0] * 81)["category"], "target")
        self.assertRaises(ValueError, r.segment, 10, 1.0, [0.0] * 41)

    def test_threshold(self):
        for v in [10, 20, 40]:
            q = r.break_even(v)
            self.assertAlmostEqual(r.target_speed(v * q), r.safe_speed(v), places=10)
            c = r.segment(v, q, [10.0] * 81)
            self.assertAlmostEqual(c["allowance"], 0.0)
            self.assertAlmostEqual(c["surplus"] - c["allowance"], c["mean"] - c["criterion"])
        ref = r.segment(10, 1.4, [10.0] * 81)
        self.assertGreater(ref["linear"], ref["criterion"])
        self.assertEqual(ref["category"], "slowdown")


if __name__ == "__main__":
    unittest.main()
