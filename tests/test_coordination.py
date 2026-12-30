import unittest
import numpy as np

from fogspeed import coordination as c


def contact(count):
    bit = c.bt.encode(np.arange(200) < count)
    return dict.fromkeys(c.FIELDS, bit)


class ControlAndAdvice(unittest.TestCase):
    def setUp(self):
        self.models = c.co.POLICIES[:1]
        self.data = {}
        for k in c.keys(self.models):
            i = c.ARMS.index(k[-1])
            self.data[k] = {"none": contact((130, 95)[i]), "ten": contact((80, 15)[i])}

    def test_paired_gains(self):
        a, keep = c.matrix(self.data, self.models)
        s = c.analyze(a, keep, self.models, 120)["all"]
        self.assertEqual(s["stops"], [80, 80])
        self.assertEqual(s["pairs"], 16000)
        self.assertEqual([r[0] for r in s["counts"]], [5600, 9600, 8400, 14800])
        self.assertAlmostEqual(s["effects"]["interaction"]["change"], 0.15)
        self.assertAlmostEqual(s["effects"]["interaction"]["p"], 2 / 64)
        self.assertEqual(s["effects"]["interaction"]["group_sign"], [0, 0, 6])
        rev = c.analyze(a[..., [2, 3, 0, 1], :, :], keep, self.models, 30)
        self.assertAlmostEqual(rev["all"]["effects"]["interaction"]["change"], -0.15)

    def test_neutral_and_failed(self):
        for k in self.data:
            self.data[k] = {} if k[-1] == "orig" else {"none": contact(20), "ten": contact(20)}
        a, keep = c.matrix(self.data, self.models)
        q = c.analyze(a, keep, self.models, 120)["all"]
        self.assertEqual(q["pairs"], 16000)
        self.assertEqual(q["stops"], [0, 80])
        self.assertEqual(q["joint_stops"]["pairs"], 0)
        self.assertIsNone(q["joint_stops"]["rates"])
        self.assertEqual(q["effects"]["interaction"]["change"], 0.0)
        self.assertEqual(q["effects"]["interaction"]["p"], 1.0)
        self.assertEqual(q["counts"][0], [0, 0, 0])
        self.assertEqual(q["counts"][2], [14400] * 3)

    def test_detection_of_errors(self):
        k = next(iter(self.data))
        self.data[k]["none"]["any"] = "00" * 25
        with self.assertRaises(ValueError):
            c.matrix(self.data, self.models)
        self.data[k].pop("none")
        with self.assertRaises(ValueError):
            c.matrix(self.data, self.models)
        self.data.pop(k)
        with self.assertRaises(ValueError):
            c.matrix(self.data, self.models)
        with self.assertRaises(ValueError):
            c.matrix({}, self.models)
        with self.assertRaises(ValueError):
            c.select([], ["unknown"])
