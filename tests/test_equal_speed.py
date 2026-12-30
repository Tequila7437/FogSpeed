"""Check the fixed comparison and the sign of the paired difference."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import equal_speed as es


class Controls(unittest.TestCase):
    def test_per_driver(self):
        a = np.linspace(1.0, 10.0, 2000).reshape(200, 10)
        with self.assertRaises(ValueError):
            es.fixed(a[:5], "nuScenes")
        for src, weights in (("nuScenes", (1, 2, 1)), ("PandaSet", (1, 2, 2))):
            x = es.fixed(a, src)
            self.assertTrue((x <= a + 1.0e-12).all())
            self.assertAlmostEqual(x[0, 0], 1.0)
            expected = sum(
                w * np.minimum(es.b.limit(v, 10), a) for v, w in zip((10, 20, 40), weights)
            ) / sum(weights)
            np.testing.assert_allclose(x, expected, rtol=0, atol=1e-14)
            self.assertGreater(x[-1, -1], x[80, 0])

    def test_direction(self):
        for src in es.b.STREETS:
            base, pairs, control = [], [], []
            for i, s in enumerate(es.b.STREETS[src]):
                for f in es.b.FOG[src]:
                    for z in "HJ" if src == "nuScenes" else "K" if f.startswith("L") else "A":
                        r = dict(policy="ltf", fog=f, seed=z, arm="g8", street=s, source=src, kind="st")
                        a, b, c = (r.copy() for _ in range(3))
                        if i:
                            a["profiles"] = {f.lstrip("SLF"): dict(no_contact=150, all_free=100)}
                            b["platoon"] = list(range(150))
                            c.update(contact_free=list(range(50)), conflict_free=50)
                        control.append(c)
                        pairs.append(b)
                        base.append(a)
            x = es.summary(control, pairs, base, src, draws=100)
            self.assertAlmostEqual(x["contrast"]["change"], 0.50 * i / (i + 1))
            self.assertAlmostEqual(x["by_visibility"][10]["fixed_conflict_free"], 0.25 * i / (i + 1))
            self.assertAlmostEqual(x["by_visibility"][40]["matched_contact_free"], 0.75 * i / (i + 1))
            self.assertEqual(x["contrast"]["two_way"]["gain"], 100)
            self.assertEqual(x["contrast"]["two_way"]["loss"], 0)
            with self.assertRaises(ValueError):
                es.summary(control[1:], pairs, base, src)
            with self.assertRaises(ValueError):
                es.summary(control + [control[1]], pairs, base, src)

    def test_release(self):
        out = es.report(es.read(), es.dd.read(), es.b.read(), draws=20)
        for src in es.b.STREETS:
            self.assertEqual(set(out[src]), set(es.b.co.POLICIES))
            for y in out[src].values():
                self.assertAlmostEqual(y["contrast"]["change"], y["contrast"]["two_way"]["change"])


if __name__ == "__main__":
    unittest.main()
