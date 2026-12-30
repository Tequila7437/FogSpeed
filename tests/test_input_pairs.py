"""Check mutually exclusive and overlapping speed failures."""

import unittest

from fogspeed import input_pairs as inputs


def event(stopped, fast, assessed=True):
    return dict(stop=stopped, fast=fast, assessed=assessed)


class InputPairs(unittest.TestCase):
    def test_transitions(self):
        stop, fast = event(True, False), event(False, True)
        overlap, short = event(True, True), event(True, False, False)
        self.assertEqual(inputs.indicators(stop, fast), [1, 1, 0, 1, 0, 1, 1, 1])
        self.assertEqual(inputs.indicators(fast, stop), [1, 0, 1, 1, 1, 0, 0, 0])
        self.assertEqual(inputs.indicators(overlap, fast), [1, 1, 0, 1, 1, 1, 0, 0])
        self.assertEqual(inputs.indicators(stop, overlap), [1, 1, 1, 1, 0, 1, 1, 0])
        self.assertEqual(inputs.indicators(short, fast), [1, 1, 0, 0, 0, 0, 0, 0])
        self.assertEqual(inputs.indicators(stop, short), [1, 1, 1, 0, 0, 0, 0, 0])

    def test_empty(self):
        with self.assertRaises(ValueError):
            inputs.summarize([])
