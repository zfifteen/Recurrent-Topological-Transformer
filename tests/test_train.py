"""Equivalence and gradient checks for the optional PyTorch decoder."""
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Install torch==2.10.0 for the trainable block")

import torch

from influence import measure, summary
from rtt import Config, initial_parameters, run
from rtt_train import Decoder
from rtt_train.__main__ import crossed_losses, experiment
from rtt_train.validation import train
from rtt_train.paired import grouped
from probe import permuted_labels


TEXTS = ["A", "A\0é?", "A\0é?BCDEF", "09FIFAEBHEEDDIEAAGCIGI?"]


class DecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)

    @torch.no_grad()
    def compare(self, cfg, *, device="cpu", dtype=torch.float64, atol=1e-10):
        model = Decoder(cfg, initial_parameters(cfg)).to(device=device, dtype=dtype)
        model.head.copy_(model.embedding.T)
        logits, trace = model(TEXTS)
        for step, t in enumerate(trace, 1):
            for i, text in enumerate(TEXTS):
                x, ref = run(text, replace(cfg, steps=step), capture=True)
                n = len(x)
                state, mask = t["states"][i].cpu(), t["support"][i].cpu()
                np.testing.assert_array_equal(mask[:n, :n], ref[-1]["support"])
                np.testing.assert_allclose(state[:n], x, atol=atol, rtol=0)
                np.testing.assert_allclose(t["self_mass"][i, :n].cpu(), ref[-1]["self_mass"],
                                           atol=atol, rtol=0)
                self.assertFalse(mask[n:].any() or mask[:, n:].any() or state[n:].any())
                if step == cfg.steps:
                    torch.testing.assert_close(logits[i], t["states"][i, n-1] @ model.head,
                                               atol=atol, rtol=0)
            torch.testing.assert_close(t["states"][1, :5], t["states"][2, :5],
                                       atol=atol, rtol=0)

    def test_mixed_length_reference_and_prefix(self):
        for k in (0, 3):
            for gain in (0, 1):
                with self.subTest(k=k, gain=gain):
                    self.compare(Config(k=k, gain=gain))

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires Apple Metal")
    def test_metal_reference(self):
        self.compare(Config(), device="mps", dtype=torch.float32, atol=1e-4)

    def test_ties_exclude_padding_and_future_bytes(self):
        cfg = Config(steps=1, k=2)
        model = Decoder(cfg, initial_parameters(cfg))
        with torch.no_grad():
            model.q.zero_()
        _, trace = model(["ab", "abcdef"])
        mask = trace[0]["support"]
        self.assertEqual(mask[0].sum().item(), 1)
        self.assertEqual(mask[1, -1].tolist(), [True, True, False, False, False, False])
        for texts in ([], [""], ["é"*33]):
            with self.assertRaises(ValueError):
                model(texts)

    def test_fixed_index_gradients(self):
        cfg = Config(steps=1)
        model = Decoder(cfg, initial_parameters(cfg))
        _, trace = model(["abcdefghi"])
        t = trace[0]
        grad, = torch.autograd.grad(t["states"].square().sum(), t["scores"])
        selected = t["support"]
        self.assertTrue(grad[selected].abs().gt(0).all())
        self.assertFalse(grad[~(selected | torch.eye(9, dtype=torch.bool))].any())

    def test_crossed_losses(self):
        # The two states read disjoint rows of each head. Class zero always
        # wins before and always loses after. Cover all four single-change pairs.
        old, new = torch.eye(8).chunk(2)
        a = torch.tensor([1., 1, 1, 1, -1, 1, -1, 1])
        b = torch.tensor([1., -1, -1, 1, -1, -1, -1, -1])
        zero = torch.zeros(8)
        left, right = torch.stack((a, zero), 1), torch.stack((b, zero), 1)
        targets = torch.zeros(4, dtype=torch.long)
        lost = ((old @ left).argmax(1) == targets) & ((new @ right).argmax(1) != targets)
        events = crossed_losses(109, lost, targets, old, new, left, right)
        self.assertEqual(events, [
            dict(update=109, row=i, block_alone_wrong=i in (0, 2), head_alone_wrong=i in (1, 2))
            for i in range(4)])
        lost[1] = False
        self.assertEqual(crossed_losses(109, lost, targets, old, new, left, right),
                         [events[0], events[2], events[3]])

    def test_grouped_split_keeps_pairs_views_and_original_label_draws(self):
        rows = [dict(pair=p, label=i % 2, view=i) for i in range(8) for p in "cfdeab"]
        ordered, targets, held = grouped(rows)
        self.assertEqual("".join(r["pair"] for r in ordered[::8]), "cfdeab")
        self.assertEqual([r["view"] for r in ordered], list(range(8)) * 6)
        self.assertEqual([r["pair"] for r, h in zip(ordered, held) if h], ["a"] * 8)
        original = permuted_labels(rows)[:, :10]
        order = [rows.index(r) for r in ordered]
        np.testing.assert_array_equal(targets[:, 1:] - 48, original[order])
        np.testing.assert_array_equal(targets[:, 0] - 48, [r["label"] for r in ordered])
        with self.assertRaisesRegex(ValueError, "eight rows"):
            grouped(rows[1:])
        with self.assertRaisesRegex(ValueError, "Unbalanced"):
            grouped([dict(rows[0], label=1)] + rows[1:])

    def test_validation_fit_preserves_order_and_short_last_batch(self):
        cfg = Config(steps=1)
        model = Decoder(cfg, initial_parameters(cfg))
        texts = [f"{i:02}?" for i in range(24)]
        targets = torch.tensor([48, 49] * 12)
        updates = []
        step = torch.optim.Adam.step

        def record(optimizer):
            updates.append(optimizer.param_groups[0]["lr"])
            return step(optimizer)

        batches = []
        hook = model.register_forward_pre_hook(
            lambda _, args: batches.append(args[0]) if torch.is_grad_enabled() else None)
        with patch.object(torch.optim.Adam, "step", record):
            correct = train(model, texts, targets)
        hook.remove()
        self.assertEqual(batches, [texts[:16], texts[16:]] * 2)
        self.assertEqual(updates, [0.005, 0.005, 0.005, 0.0025])
        with torch.no_grad():
            self.assertEqual(correct, int((model(texts)[0].argmax(1) == targets).sum()))

    def test_training_checkpoint_and_edit_counts(self):
        cfg = Config()
        texts = ["05ABBCCDDA?", "05ABBCCADE?"]
        targets = torch.tensor([ord("1"), ord("0")])
        reference = [[s["support"] for s in run(t, cfg, capture=True)[1]] for t in texts]
        expected = [measure(t, cfg, donor, policies=False)
                    for t, donor in zip(texts, reversed(reference))]
        rates = []
        step = torch.optim.Adam.step

        def record(optimizer):
            rates.append(optimizer.param_groups[0]["lr"])
            return step(optimizer)

        with tempfile.TemporaryDirectory() as d, patch.object(torch.optim.Adam, "step", record):
            path = Path(d) / "model.pt"
            result = experiment(cfg, texts, targets, [1, 0], path)
            trained = torch.load(path, weights_only=True)["state"]
            tapered = torch.load(path.with_suffix(".taper.pt"), weights_only=True)["state"]
        self.assertEqual(rates[:240], [0.005] * 240)
        self.assertEqual(rates[240:300], [0.005] * 60)
        np.testing.assert_allclose(rates[300:], np.arange(60, 0, -1) * (0.005 / 60))
        for mode, record in result["before"].items():
            for key, value in summary(np.array([e[mode] for e in expected])).items():
                self.assertEqual(record[key], value)
        # Optimization can lose a previously correct prediction. Check the final
        # score against the checkpoint, independent of when accuracy peaked.
        restored = Decoder(cfg, initial_parameters(cfg))
        restored.load_state_dict(trained)
        logits = restored(texts)[0].detach()
        correct = (logits.argmax(1) == targets).nonzero().flatten().tolist()
        self.assertEqual(result["after"]["adaptive"]["correct_ids"], correct)
        self.assertEqual(result["after"]["adaptive"]["correct"], len(correct))
        loss = torch.nn.functional.cross_entropy(logits, targets).item()
        self.assertAlmostEqual(result["full_loss"], loss, delta=1e-6)
        self.assertLess(loss, np.log(256))
        restored.load_state_dict(tapered)
        logits = restored(texts)[0].detach()
        self.assertEqual(result["taper"]["correct_ids"],
                         (logits.argmax(1) == targets).nonzero().flatten().tolist())
        self.assertAlmostEqual(result["taper"]["loss"],
                               torch.nn.functional.cross_entropy(logits, targets).item(), delta=1e-6)
        self.assertEqual(result["after"]["frozen"]["turnover"], 0)
        self.assertEqual(result["head_late"]["keep_wins"], 0)
        self.assertEqual(result["head_late"]["keep_losses"], 0)
        for record in (result["late"], result["head_late"]):
            self.assertEqual(len(record["persistent"]), record["regressions"] - record["prevented"])
        for event in result["head_late"]["persistent"]:
            self.assertTrue(event["head_alone_wrong"])
            self.assertFalse(event["block_alone_wrong"])
        for name, initial in Decoder(cfg, initial_parameters(cfg)).named_parameters():
            self.assertTrue(trained[name].isfinite().all())
            self.assertFalse(torch.equal(initial, trained[name]), name)

    @torch.no_grad()
    def test_route_interventions(self):
        cfg = Config()
        model = Decoder(cfg, initial_parameters(cfg))
        _, trace = model(TEXTS, freeze=True)
        routes = [t["support"] for t in trace]
        self.assertTrue(all(torch.equal(m, routes[0]) for m in routes))
        _, replay = model(TEXTS, replay=routes)
        self.assertTrue(torch.equal(replay[-1]["states"], trace[-1]["states"]))
        for i, text in enumerate(TEXTS):
            x, _ = run(text, cfg, freeze_routes=True)
            np.testing.assert_allclose(trace[-1]["states"][i, :len(x)], x, atol=1e-10, rtol=0)
        for row, col in ((0, 1), (1, 0), (8, 0)):
            bad = [m.clone() for m in routes]
            bad[0][1, row, col] ^= True
            with self.assertRaises(ValueError):
                model(TEXTS, replay=bad)
