from collections import Counter
from importlib.util import find_spec
from unittest import TestCase, skipUnless

from retrieval import LETTERS, path


@skipUnless(find_spec("torch"), "Requires torch")
class PairedRenameTests(TestCase):
    def test_pair_labels_balance_and_split(self):
        from rtt_train.paired_rename import pairs, panel
        from rtt_train.retrieval_diagnostic import mapping
        data, reserved = panel()
        self.assertEqual(Counter((t[17], t[16]) for t, a in data),
                         Counter({(h, x): 160 for h in "12" for x in LETTERS}))
        stream = pairs(401, reserved)
        for step in range(14):
            rows, index = next(stream)
            self.assertEqual(Counter((t[17], a) for t, a in rows),
                             Counter({(h, x): 3 for h in "12" for x in LETTERS}))
            for i, ((t, a), (u, b)) in enumerate(zip(rows, rows[24:])):
                shift = 1 + step % 7 if i % 12 < 8 else 4
                rename = str.maketrans(LETTERS, LETTERS[shift:] + LETTERS[:shift])
                self.assertEqual((u, b), (t.translate(rename), a.translate(rename)))
                self.assertEqual(index[i].tolist(), [(j+shift) % 8 for j in range(8)])
                for text, answer in [(t, a), (u, b)]:
                    self.assertNotIn(mapping(text), reserved)
                    self.assertEqual(path(text)[-1], answer)

    def test_penalty_matches_both_directions_after_alignment(self):
        import torch
        from rtt_train.paired_rename import consistency
        x = torch.arange(8, dtype=torch.float64)[None]
        index = (torch.arange(8)[None] + 3) % 8
        self.assertEqual(consistency(torch.cat((x, x.roll(3, 1))), index), 0)
        z = torch.cat((x, x)).requires_grad_()
        penalty = consistency(z, index)
        p, q = x.softmax(1), x.roll(-3, 1).softmax(1)
        self.assertAlmostEqual(penalty.item(), .5*(p*(p/q).log()+q*(q/p).log()).sum().item())
        penalty.backward()
        self.assertTrue((z.grad.abs().sum(1) > 0).all())

    def test_recount_and_gate_boundaries(self):
        from rtt_train.rename_report import SEEDS, by_start, decision, panel
        rows, _ = panel()
        pred = dict(rows)
        t = next(t for t, _ in rows if t[16:18] == "F2")
        pred[t] = "F"
        self.assertEqual(by_start(rows, pred), [[160]*8, [160]*5 + [159, 160, 160]])
        with self.assertRaises(ValueError):
            by_start(rows, {})
        records = {s: dict(hits={56000: [1152, 1152], 64000: [1152, 1152]}) for s in SEEDS}
        records[401]["hits"][56000][0] = 1151
        records[402]["hits"][64000][1] = 1151
        self.assertTrue(decision(records)["passed"])
        records[403]["hits"][56000][1] = 1151
        self.assertFalse(decision(records)["passed"])
        del records[404]
        with self.assertRaises(ValueError):
            decision(records)


class GateRecordTests(TestCase):
    def test_all_letters_at_both_decision_checkpoints(self):
        import json
        from pathlib import Path
        report = json.loads(Path("examples/paired-rename.json").read_text())
        self.assertEqual(list(report["seeds"]), list(map(str, range(401, 411))))
        successes = []
        for seed, rec in report["seeds"].items():
            self.assertEqual(list(rec["hits"]), list(map(str, range(8000, 64001, 8000))))
            for step, hits in rec["hits"].items():
                one, two = rec["by_start"][step]
                for counts in (one, two):
                    self.assertEqual(len(counts), 8)
                    self.assertTrue(all(0 <= n <= 160 for n in counts))
                self.assertEqual([sum(one), sum(two)], hits)
            if all(min(rec["hits"][k]) >= 1152 for k in ("56000", "64000")):
                successes.append(int(seed))
        self.assertEqual(successes, report["successes"])
        self.assertEqual(successes, [402, 403, 404, 405, 406, 409])
        self.assertEqual(report["passed"], len(successes) >= 8)
