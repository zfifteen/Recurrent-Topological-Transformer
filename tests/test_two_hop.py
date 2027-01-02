from collections import Counter
from importlib.util import find_spec
from unittest import TestCase, skipUnless

from retrieval import LETTERS, TRAIN, path


@skipUnless(find_spec("torch"), "Requires torch")
class TwoHopTests(TestCase):
    def test_panel_and_batch(self):
        from rtt_train.two_hop import panel, stream
        from rtt_train.retrieval_diagnostic import mapping, written_panel
        from rtt_train.retrieval_report import shape
        rows, reserved = panel()
        self.assertEqual(len(reserved), 1280)
        self.assertTrue(reserved.isdisjoint(written_panel()[1]))
        self.assertEqual(Counter((mapping(t), t[17]) for t, _ in rows),
                         Counter((m, h) for m in reserved for h in "12"))
        self.assertEqual(Counter((shape(t), t[17], a) for t, a in rows),
                         Counter({("+".join(map(str, s)), h, a): 32
                                  for s in TRAIN for h in "12" for a in LETTERS}))
        self.assertTrue(all(path(t)[-1] == a and len(set(path(t))) == int(t[17])+1
                            for t, a in rows))
        a, b = stream(301, reserved), stream(301, reserved)
        seen = set()
        for _ in range(20):
            batch = next(a)
            self.assertEqual(batch, next(b))
            self.assertEqual(Counter((t[17], y) for t, y in batch),
                             Counter({(h, x): 3 for h in "12" for x in LETTERS}))
            for t, y in batch:
                self.assertNotIn(t, seen)
                seen.add(t)
                self.assertNotIn(mapping(t), reserved)
                self.assertEqual(path(t)[-1], y)

    def test_gate_both_hops_and_checkpoints(self):
        from unittest.mock import patch
        from rtt_train.two_hop_report import gate_report, SEEDS
        counts = {s: {56000: [1152, 1152], 64000: [1280, 1280]} for s in SEEDS}
        counts[301][56000][1] = 1151
        counts[302][64000][0] = 1151
        with patch("rtt_train.two_hop_report.records", return_value=counts):
            report = gate_report()
            self.assertTrue(report["passed"])
            self.assertEqual(report["successes"], list(range(303,311)))
            counts[310][56000][0] = 1151
            self.assertFalse(gate_report()["passed"])
