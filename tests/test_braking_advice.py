from itertools import product
import unittest
import numpy as np
from fogspeed import braking_advice as ba


class AdviceTest(unittest.TestCase):
    def test_same_desired_speed(self):
        base = {"v0": np.linspace(0.5, 12, 2000).reshape(200, 10)}
        want = base["v0"].copy()
        fixed = ba.parameters(base, 20, "fixed")["v0"]
        speeds = [ba.parameters(base, v, "ten")["v0"] for v in (10, 20, 20, 40)]
        self.assertTrue(np.array_equal(fixed, np.mean(speeds, 0)))
        self.assertTrue(np.any(fixed != speeds[1]))
        self.assertTrue(np.array_equal(base["v0"], want))
        self.assertTrue(np.all(speeds[1] <= ba.parameters(base, 20, "single")["v0"]))
        with self.assertRaises(ValueError):
            ba.parameters(base, 40, "x")

    def test_benefit_and_cost(self):
        z = ba.bt.encode(np.zeros(200, bool))
        bad = ba.bt.encode(np.arange(200) < 50)
        model = ba.co.POLICIES[0]
        refs, rows = [], []
        for s, f, h, a in product(ba.co.NUSCENES, ba.co.STOP, "HJ", ba.bt.ARMS):
            ref = dict(policy=model, kind="st", street=s, fog=f, seed=h, arm=a, report=80)
            row = dict(ref)
            if a == "tight" or h == "H":
                for rule in ba.RULES:
                    conflict = bad if a == "tight" and rule != "ten" else z
                    row[rule] = dict(immediate=conflict, contact=z, any=conflict, any_contact=z)
                ref.update({k: row["none"][k] for k in ba.bt.FIELDS})
            refs.append(ref)
            rows.append(row)
        lookup = ba.validate(rows, refs, [model])
        left = ("realtime", "none")
        q = ba.paired(lookup, [model], left, ("tight", "none"), draws=20)
        self.assertEqual(q["joint"]["change"], 0.25)
        self.assertEqual(q["conflict"]["change"], 0.25)
        self.assertEqual(q["conflict"]["n"], 8000)
        self.assertEqual(q["contact_free"]["change"], 0.5)
        p = ba.paired(lookup, [model], left, ("tight", "ten"), vis=20)
        self.assertEqual(p["joint"]["n"], 8000)
        self.assertEqual(p["joint"]["change"], 0.5)
        self.assertEqual(p["conflict"]["change"], 0.0)
        rows[0]["none"]["immediate"] = bad
        with self.assertRaises(ValueError):
            ba.validate(rows, refs, [model])
