"""Equivalence and gradient checks for the optional PyTorch decoder."""
from dataclasses import replace
from importlib.util import find_spec
import unittest

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Install torch==2.10.0 for the trainable block")

import torch

from rtt import Config, initial_parameters, run
from rtt_train import Decoder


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
