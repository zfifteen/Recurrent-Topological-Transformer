from collections import Counter
from importlib.util import find_spec
from itertools import repeat
from unittest import TestCase, skipUnless
from unittest.mock import patch


@skipUnless(find_spec("torch"), "Requires torch")
class ReliabilityTests(TestCase):
    def test_cumulative_boundaries(self):
        from rtt_train.reliability import cumulative
        with patch("rtt_train.reliability.hop_rows", lambda seed, hop, reserved: repeat(hop)):
            it = cumulative(103, set())
            for step in range(1, 64001):
                rows = next(it)
                if step in (1, 8000, 8001, 24000, 24001, 64000):
                    n = 1 + (step > 8000) + (step > 24000)
                    self.assertEqual(Counter(rows), Counter({h: 48//n for h in range(1, n+1)}))
            self.assertIsNone(next(it, None))

    def test_all_hops_both_checkpoints_priority(self):
        from rtt_train.reliability import choose
        scores = {f"{recipe}-{seed}": {s: [1152]*3 for s in (end-8000, end)}
                  for seed in (103, 104, 105) for recipe, end in (("C1", 128000), ("C2", 64000))}
        self.assertEqual(choose(scores)["recipe"], "C2")
        scores["C2-103"][56000][0] = 1151
        self.assertEqual(choose(scores)["recipe"], "C1")
        scores["C1-105"][128000][1] = 1151
        self.assertIsNone(choose(scores)["recipe"])
        self.assertEqual(choose(scores)["qualified"], {"C1": [103,104], "C2": [104,105]})

    def test_mixed_stream_prefix(self):
        from rtt_train.retrieval_diagnostic import ordered_batches, written_panel
        _, reserved = written_panel()
        a, b = [ordered_batches(104, False, reserved, n) for n in (64000, 128000)]
        for _ in range(10):
            self.assertEqual(next(a), next(b))
