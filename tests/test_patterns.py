from importlib.util import find_spec
from unittest import TestCase, skipUnless

from retrieval import LETTERS, path


@skipUnless(find_spec("torch"), "Requires torch")
class PatternTests(TestCase):
    def test_donor_positions_and_targets(self):
        from rtt_train.patterns import donors
        t = "ABBCCDDEEFFGGHHAA2?"
        renamed, moved, short, target, first = donors(t)
        self.assertEqual(set(renamed[:16:2]), set(LETTERS))
        self.assertTrue(all(a != b for a, b in zip(t[:17], renamed[:17])))
        self.assertEqual(path(renamed), list("BCD"))
        self.assertEqual(path(moved), path(t))
        self.assertEqual((moved[1], target), ("C", "B"))
        self.assertEqual((short, first), (t[:17]+"1?", "B"))

    def test_schedule(self):
        import torch
        from rtt_train.patterns import schedule
        masks = schedule()
        self.assertTrue(torch.equal(masks.any(0), torch.ones(19, 19, dtype=torch.bool).tril(-1)))
        for mask in masks:
            self.assertEqual(mask.sum(1).tolist(), [min(i, 5) for i in range(19)])

    def test_full_matrix_replay_and_causal_prefix(self):
        import torch
        from rtt_train.patterns import evaluate
        from rtt_train.two_hop import dense
        model = dense(101).eval()
        texts = ["ABCD", "ABGH"]
        with torch.inference_mode():
            logits, trace = evaluate(model, texts)
            weights = [s["attention"] for s in trace]
            copied, _ = evaluate(model, texts, attention=weights)
            self.assertTrue(torch.equal(copied, logits))
            for step in trace:
                self.assertTrue(torch.equal(*step["states"][:, :2]))
            _, changed = evaluate(model, texts, attention=[w.flip(0) for w in weights])
            self.assertFalse(torch.equal(changed[-1]["states"], trace[-1]["states"]))
            for step in changed:
                self.assertTrue(torch.equal(*step["states"][:, :2]))

    def test_invalid_replay(self):
        import torch
        from rtt_train.two_hop import dense
        model = dense(101).eval()
        texts = ["ABC", "AB"]
        with torch.no_grad():
            weights = [s["attention"] for s in model(texts)[1]]
            model(texts, attention=weights)
            for i, row in [(0, [0, 1, 0]), (0, [.5, 0, 0]), (1, [-1, 2, 0]),
                           (1, [float("nan"), 0, 0]), (2, [1, 0, 0])]:
                bad = weights[0].clone()
                bad[1, i] = torch.tensor(row)
                with self.assertRaises(ValueError):
                    model(texts, attention=[bad] + weights[1:])
            with self.assertRaises(ValueError):
                model(texts, attention=weights[:3])
            with self.assertRaises(ValueError):
                model.train()(texts, attention=weights)
        with self.assertRaises(ValueError):
            model.eval()(texts, attention=weights)
