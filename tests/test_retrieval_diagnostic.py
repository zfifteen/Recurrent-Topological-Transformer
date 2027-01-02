from collections import Counter
from importlib.util import find_spec
from unittest import TestCase, skipUnless

from retrieval import LETTERS, TRAIN, path


@skipUnless(find_spec("torch"), "Requires torch")
class DiagnosticTests(TestCase):
    def test_two_off_path_edits(self):
        from rtt_train.retrieval_diagnostic import matched
        from rtt_train.retrieval_report import baselines, shape
        text = "ABBCCDDEEAFGGFHHA3?"
        edited = matched(text)
        self.assertEqual(edited, "ABBCCDDEEAFFGGHHA3?")
        self.assertEqual(path(text), list("ABCD"))
        self.assertEqual(path(text), path(edited))
        self.assertEqual((shape(text), shape(edited)), ("5+2+1", "5+1+1+1"))
        self.assertEqual(baselines(text), [0, 0, 0, 1, 1, 1, 1/8, 1/7, 1/5, 1/4])
        self.assertEqual(baselines(edited)[-1], 1/2)

    def test_fresh_panel(self):
        from rtt_train.retrieval_diagnostic import candidates, matched
        from rtt_train.retrieval_report import panel_checks
        panel = {}
        edited = set()
        for s, group in candidates():
            for t, a in group[:128]:
                panel[t] = a
                if s == (5, 2, 1):
                    edited.add(matched(t))
        self.assertEqual(len(edited), 3072)
        self.assertEqual(panel_checks(panel, 128)[2][:6], [0, 0, 20, 20, 40, 40])
