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

    def test_mapping_split(self):
        from rtt_train.retrieval_diagnostic import mapping, written_panel
        from rtt_train.retrieval_report import panel_checks
        panel, reserved = written_panel()
        self.assertEqual(len(reserved), 1280)
        self.assertEqual(Counter(mapping(t) for t, _ in panel), Counter(dict.fromkeys(reserved, 3)))
        self.assertEqual(panel_checks(dict(panel), 32)[2][:6], [0, 0, 20, 20, 40, 40])
        for t, a in panel:
            self.assertEqual(path(t)[-1], a)
            self.assertEqual(len(set(path(t))), int(t[17])+1)
            self.assertEqual(mapping(t), mapping(t[2:16]+t[:2]+"H3?"))

    def test_same_exposure(self):
        from rtt_train.retrieval_diagnostic import mapping, ordered_batches, written_panel
        from rtt_train.retrieval_report import shape
        _, reserved = written_panel()
        mixed, ordered = [list(ordered_batches(103, order, reserved, 100)) for order in (False, True)]
        for group in mixed:
            self.assertEqual(Counter(t[17] for t, _ in group), Counter(dict.fromkeys("123", 16)))
        self.assertEqual(sorted(r for group in mixed for r in group),
                         sorted(r for group in ordered for r in group))
        rows = [r for group in ordered for r in group]
        self.assertEqual(len(set(rows)), 4800)
        self.assertEqual(Counter((shape(t), t[17], a) for t, a in rows),
                         Counter({("+".join(map(str, s)), h, a): 40
                                  for s in TRAIN for h in "123" for a in LETTERS}))
        self.assertFalse(reserved.intersection(mapping(t) for t, _ in rows))
        self.assertEqual(["".join(sorted(t[17] for t, _ in group)) for group in ordered],
                         ["1"*48]*33 + ["1"*16+"2"*32] + ["2"*48]*32
                         + ["2"*32+"3"*16] + ["3"*48]*33)

    def test_training_shape_totals(self):
        import json
        from pathlib import Path
        report = json.loads(Path("examples/retrieval-diagnostic-a.json").read_text())
        for seed, expected in (("101", 252), ("102", 311)):
            rec = report[seed]
            self.assertEqual(rec["development"]["32000"][2], expected)
            self.assertEqual(list(map(sum, zip(*rec["by_shape"].values()))), rec["fresh"])
            for h, (flips, fixed, lost) in enumerate(rec["flips_fixed_lost"]):
                self.assertGreaterEqual(flips, fixed+lost)
                self.assertEqual(rec["by_shape"]["5+2+1"][h]+fixed-lost, rec["edited"][h])
        self.assertLess(sum(report[s]["fresh"][2] for s in ("101","102")), 9216)

    def test_factorial_record(self):
        import json
        from pathlib import Path
        from statistics import mean
        report = json.loads(Path("examples/retrieval-diagnostic-b.json").read_text())
        cells = report["checkpoints"]
        self.assertEqual(len(cells), 12)
        for scores in cells.values():
            self.assertEqual(sorted(map(int, scores)), list(range(8000, 64001, 8000)))
            for counts in scores.values():
                self.assertEqual(len(counts), 3)
                self.assertTrue(all(0 <= k <= 1280 for k in counts))
        for i, seed in enumerate((103, 104, 105)):
            a, b, c, d = [cells[f"B-{seed}-{p}-{o}"]["64000"][2] for p in (4, 8)
                          for o in ("mixed", "ordered")]
            expected = {"depth": mean([c-a, d-b]), "order": mean([b-a, d-c]),
                        "interaction": (d-b)-(c-a)}
            for label, effect in expected.items():
                self.assertAlmostEqual(report["effects"][label]["paired_pp"][i], effect*100/1280)
