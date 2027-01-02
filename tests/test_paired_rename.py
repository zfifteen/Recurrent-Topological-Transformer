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
