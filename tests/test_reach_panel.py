"""Track the same platoon across approaches, including ties and mixed shifts."""

import unittest
import numpy as np
from visuals.reach_panel import unique


class PlatoonChanges(unittest.TestCase):
    def test_repeated_platoons(self):
        five = np.array([[6, 6, 6, 6, 0, 6, 5], [6, 6, 6, 6, 6, 5, 7]])
        six = np.array([[7, 0, 0, 11, 6, 9, 0], [8, 0, 9, 7, 0, 0, 0]])
        expected = dict(eligible=6, every=4, further=2, clear=2, other=2)
        self.assertEqual(unique(five, six), expected)
        self.assertEqual(unique(five.repeat(5, 0), six.repeat(5, 0)), expected)

    def test_impossible_contact_or_missing_pair(self):
        a = np.array([[6, 0]])
        for b in (a.T, a[0], a * 2, -a):
            self.assertRaises(ValueError, unique, a, b)
        self.assertRaises(ValueError, unique, a[:0], a[:0])


if __name__ == "__main__":
    unittest.main()
