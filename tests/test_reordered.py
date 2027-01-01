from importlib.util import find_spec
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Install torch==2.10.0 for the trainable block")

from rtt_train.reordered import reverse
from rtt_train.reordered_summary import ranking


class ReorderedTests(unittest.TestCase):
    def test_preserves_edge_orientation(self):
        text = "04ABBCDA?"
        self.assertEqual(reverse(text), "04DABCAB?")
        self.assertEqual(reverse(reverse(text)), text)

    def test_rank_disjoint_seeds_and_ties(self):
        x = np.tile([0, 1, 2, 2, 4, 5, 6], (20, 1))
        x[10:] = -x[10:]
        # In the tie for third lowest, column index 2 precedes 3.
        y = np.zeros_like(x)
        y[10:, 2] = 6
        y[10:, 4:] = 1
        np.testing.assert_array_equal(ranking(x, y), [-1]*10)
        np.testing.assert_array_equal(ranking(x, x), [-4]*10)
