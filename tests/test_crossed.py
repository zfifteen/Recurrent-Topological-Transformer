from importlib.util import find_spec
import unittest

if find_spec("torch") is None:
    raise unittest.SkipTest("Install torch==2.10.0 for the trainable block")

from rtt_train.crossed import COLUMNS
from rtt_train.crossed_summary import grid, interval


class CrossedTests(unittest.TestCase):
    def test_complete_paired_contrasts(self):
        data = grid()
        self.assertEqual(len(data), 420)
        expected = {"first": (0.03472, -10.86213, 10.93157),
                    "second": (-3.32031, -11.95428, 5.31366)}
        for b, cols in COLUMNS.items():
            d = []
            for seed in range(37, 57):
                hits = [int(data[b, seed, c]["hits600"]) for c in cols]
                d.append((hits[0] - sum(hits[1:])/(len(cols)-1))*100/64)
            self.assertEqual(interval(d), expected[b])

    def test_interval_uses_twenty_seeds(self):
        self.assertEqual(interval([1, -1]*10), (0, -0.48017, 0.48017))
