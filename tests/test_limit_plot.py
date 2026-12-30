import unittest
from visuals.limit_plot import boundary, points, trial


class PlottedRates(unittest.TestCase):
    def test_best_mixture_coordinates(self):
        xy = {key: (1.0, 5.0) for key in trial.RULES}
        xy.update({"2.0": (3.0, 1.0), "3.0": (2.0, 1.0), "ten": (2.0, 4.0)})
        x, y, vertical, horizontal = boundary(xy)
        self.assertEqual(vertical, (2.0, 3.0))
        self.assertEqual(horizontal, (1.5, 4.0))
        self.assertEqual(y.tolist(), [5.0, 3.0, 1.0])
        xy["ten"] = (4.0, 0.0)
        self.assertRaises(ValueError, boundary, xy)

    def test_denominators(self):
        all_rules = {k: dict(no_contact=100, meters=23.0) for k in trial.RULES}
        sample = dict(approaches=2, qualifying=1, limits=all_rules)
        self.assertEqual(points(sample)["ten"], (23.0, 25.0))
        all_rules["fixed"]["no_contact"] = 201
        self.assertRaises(ValueError, points, sample)
        del all_rules["fixed"]
        self.assertRaises(ValueError, points, sample)
