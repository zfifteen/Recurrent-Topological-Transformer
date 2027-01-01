"""Equivalence and gradient checks for the optional PyTorch decoder."""
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Install torch==2.10.0 for the trainable block")

import torch

from evaluation import visible_conflicts
from influence import measure, summary
from rtt import Config, initial_parameters, run
from rtt_train import Decoder
from rtt_train.__main__ import crossed_losses, diagnostics, experiment, verify
from rtt_train.check_identity import compare as compare_identity
from rtt_train.check_match_mass import compare as compare_mass
from rtt_train.check_paired import compare as compare_paired, reconstruct
from rtt_train.check_tiny import compare as compare_tiny
from rtt_train.fit_loss import fit as fit_loss
from rtt_train.identity import evaluate as evaluate_identity
from rtt_train.identity_routes import audit as audit_identity
from rtt_train.match_mass import ablate
from rtt_train.size_shift import changes
from rtt_train.validation import train
from rtt_train.paired import grouped
from probe import permuted_labels
from scheduling import named_splits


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

    @torch.no_grad()
    def test_meeting_identity_is_causal_and_invariant_to_renaming(self):
        cfg = Config()
        texts = ["11ABBA", "11ABBAMAM?", "11MBBMAMA?"]
        renamed = [t.translate(str.maketrans("AM", "MA")) for t in texts]
        for bias in (0, 1):
            model = Decoder(cfg, initial_parameters(cfg), meeting_bias=bias)
            model.head.copy_(model.embedding.T)
            verify(model, texts)
            logits, steps = model(texts)
            # Isolate renaming from moving the same input to another batch row.
            other, swapped = model(renamed)
            torch.testing.assert_close(logits, other, rtol=0, atol=0)
            self.assertEqual(texts[1], renamed[2])
            torch.testing.assert_close(logits[1], other[2], rtol=0, atol=1e-10)
            _, extended = model([texts[1], *texts[1:]])
            for step, swap, longer in zip(steps, swapped, extended, strict=True):
                for key in ("states", "support", "scores"):
                    torch.testing.assert_close(step[key], swap[key], rtol=0, atol=0)
                self.assertTrue(torch.equal(step["support"][1], swap["support"][2]))
                for key in ("states", "scores"):
                    torch.testing.assert_close(step[key][1], swap[key][2], rtol=0, atol=1e-10)
                self.assertTrue(torch.equal(step["states"][0, :6], longer["states"][0, :6]))
                self.assertTrue(torch.equal(step["support"][0, :6], longer["support"][0, :6]))
                self.assertFalse(step["states"][0, 6:].any())
                self.assertFalse(step["support"][0, 6:].any())

    @torch.no_grad()
    def test_conflict_scores_skip_first_and_add_to_same_name(self):
        texts = ["11ABCA", "11ABCABC?"]
        cfg = Config(k=6)
        for offset in (1, 3):
            model = Decoder(cfg, initial_parameters(cfg), meeting_bias=1, conflict_offset=offset)
            verify(model, texts)
            _, steps = model(texts)
            _, extended = model([texts[1], texts[1]])
            _, renamed = model([t.translate(str.maketrans("ABC", "CAB")) for t in texts])
            for a, b, c in zip(steps, extended, renamed, strict=True):
                self.assertTrue(torch.equal(a["states"][0, :6], b["states"][0, :6]))
                self.assertFalse(a["support"][0, 6:].any())
                for name in ("states", "support", "scores"):
                    self.assertTrue(torch.equal(a[name], c[name]))
            model.q.zero_()
            _, steps = model(texts)
            expected = torch.zeros_like(steps[0]["scores"])
            expected[:, 5, 2] = expected[1, 6, 3] = expected[1, 7, 4] = 1
            expected[:, 5, 5-offset] += 1
            expected[1, 7, 7-offset] += 1
            for step in steps:
                self.assertTrue(torch.equal(step["scores"], expected))
        for bias, offset in ((None, 1), (1, 2), (1, 0), (1, -1)):
            with self.assertRaises(ValueError):
                Decoder(cfg, initial_parameters(cfg), meeting_bias=bias, conflict_offset=offset)
            with self.assertRaises(ValueError):
                run(texts[1], cfg, meeting_bias=bias, conflict_offset=offset)

    def test_match_mass_counts_only_earlier_names_and_backpropagates(self):
        cfg = Config(k=0, steps=1)
        model = Decoder(cfg, initial_parameters(cfg), meeting_bias=1, match_gain=1)
        with torch.no_grad():
            model.q.zero_()
            model.v.zero_()
            model.o.copy_(torch.eye(cfg.width))
            model.up.zero_()
        _, (step,) = model(["11MBMAM?"])
        expected = torch.zeros_like(step["match_mass"])
        expected[0, 4] = np.e / (4 + np.e)
        expected[0, 6] = 2 * np.e / (5 + 2 * np.e)
        torch.testing.assert_close(step["match_mass"], expected, atol=1e-14, rtol=0)
        base = model.embedding[list(b"11AAAAA?")] + 0.25 * model.positions[:8]
        change = torch.zeros_like(base)
        change[:, 0] = 0.5 * expected[0]
        torch.testing.assert_close(step["states"][0], base + change, atol=1e-14, rtol=0)
        step["states"][0, 6, 0].backward()
        self.assertGreater(model.q.grad.abs().sum().item(), 0)

    @torch.no_grad()
    def test_dense_match_reference_prefix_padding_renaming_and_control(self):
        cfg = Config(k=0)
        texts = ["11ABCA", "11ABCABC?"]
        _, original = Decoder(cfg, initial_parameters(cfg), meeting_bias=1)(texts)
        for gain in (0, 1):
            model = Decoder(cfg, initial_parameters(cfg), meeting_bias=1, match_gain=gain)
            verify(model, texts)
            _, steps = model(texts)
            _, extended = model([texts[1], texts[1]])
            _, renamed = model([t.translate(str.maketrans("ABC", "CAM")) for t in texts])
            for i, step in enumerate(steps):
                for key in ("match_mass", "states", "support"):
                    self.assertTrue(torch.equal(step[key], renamed[i][key]))
                    self.assertTrue(torch.equal(step[key][0, :6], extended[i][key][0, :6]))
                    self.assertFalse(step[key][0, 6:].any())
                if gain == 0 or i == 0:
                    self.assertTrue(torch.equal(step["states"][1, -1], original[i]["states"][1, -1]))
                if gain == 0:
                    self.assertTrue(torch.equal(step["states"], original[i]["states"]))
        for k, bias, offset, gain in ((3, 1, None, 1), (0, None, None, 0),
                                      (0, 1, 3, 1), (0, 1, None, 2)):
            options = dict(meeting_bias=bias, conflict_offset=offset, match_gain=gain)
            with self.assertRaises(ValueError):
                Decoder(Config(k=k), initial_parameters(cfg), **options)
            with self.assertRaises(ValueError):
                run(texts[1], Config(k=k), **options)

    @torch.no_grad()
    def test_disabling_match_mass_keeps_weights_and_reads_real_question_marks(self):
        cfg = Config(k=0, seed=37)
        model = Decoder(cfg, initial_parameters(cfg), meeting_bias=1, match_gain=1)
        model.head.copy_(model.embedding.T)
        control = Decoder(cfg, initial_parameters(cfg), meeting_bias=1)
        control.load_state_dict(model.state_dict())
        texts = ["03ABBCCA?", "04ABBC?"]
        y = np.array([0, 1])
        logits, steps = model(texts)
        off, baseline = control(texts)
        hits = (logits[:, 48:50].argmax(1).numpy() == y).astype(int)
        disabled, stats = ablate(model, texts, y, hits)
        np.testing.assert_array_equal(disabled, off[:, 48:50].argmax(1).numpy() == y)
        self.assertEqual(stats["corrected"] - stats["lost"], (hits - disabled).sum())
        for i, (a, b) in enumerate(zip(steps, baseline, strict=True)):
            delta = a["states"] - b["states"]
            self.assertAlmostEqual(stats["mean_query_change"][i],
                                   float((delta[0, 8].norm() + delta[1, 6].norm()) / 2))
            mass = a["match_mass"]
            self.assertAlmostEqual(stats["mean_match_mass"][i],
                                   float((mass[0, [4, 6, 7]].sum() + mass[1, 4]) / 4))
        self.assertEqual(stats["mean_query_change"][0], 0)
        self.assertGreater(stats["mean_query_change"][1], 0)

    def test_binary_loss_uses_own_fitting_labels_and_omitted_margin(self):
        cfg = Config(k=0, steps=1)
        model = Decoder(cfg, initial_parameters(cfg), meeting_bias=1, match_gain=0)
        with torch.no_grad():
            model.head[:, 49].fill_(0.1)
            model.head[:, 0].fill_(100)
        fit = ["05ABBCCDDA?", "05ABBCCADE?"]
        check = ["05ABCD?", "05ABAC?", "05BCEE?", "05AA?"]
        y = torch.tensor([49, 48])
        _, counts = evaluate_identity(model, fit, y, check, np.array([0, 0, 1, 1]),
                                      np.arange(4).reshape(2, 2))
        with torch.no_grad():
            scores = model(fit)[0][:, 49].numpy()
            margins = model(check)[0][:, 49].numpy()
        self.assertAlmostEqual(counts["fit_ce"], np.logaddexp(0, [-scores[0], scores[1]]).mean())
        self.assertAlmostEqual(counts["median_abs_margin"], np.median(abs(margins)))

    def test_fit_loss_counts_completed_updates_including_last(self):
        class Scripted(torch.nn.Module):
            def __init__(self, crossing):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(0.0))
                self.step = -1
                self.crossing = crossing

            def forward(self, texts):
                self.step += 1
                logits = torch.zeros(1, 50)
                if self.step == self.crossing:
                    logits[0, 49] = 1
                return logits + self.scale * 0, ()

        for crossing in (None, 150, 600):
            model = Scripted(crossing)
            result = fit_loss(model, ["?"], torch.tensor([1]))
            self.assertEqual(model.step, 600)
            self.assertEqual(result["first_below"], crossing)
            for step in (150, 300, 600):
                self.assertEqual(result["measurements"][step]["correct"], int(step == crossing))

    def test_margin_shift_counts_spurious_and_missed_changes_separately(self):
        active = np.array([1, 0, 1, 0, 1, 0])
        disabled = np.array([0, 1, 0, 1, 1, 0])
        shifted = np.array([1, 0, 1, 1, 0, 0])
        expected = dict(reproduced=3, missed=1, introduced=1, shifted_bits="101100")
        self.assertEqual(changes(active, disabled, shifted), expected)
        expected["shifted_bits"] = "010011"
        self.assertEqual(changes(1 - active, 1 - disabled, 1 - shifted), expected)

    def test_odd_cycle_requires_both_bytes_of_every_visible_conflict(self):
        text = "03ABBCCA?"
        mask = np.zeros((len(text), len(text)), dtype=bool)
        mask[-1, 2:-1] = True
        self.assertEqual(visible_conflicts(text, [mask])[1:], (1, True))
        mask[-1, 7] = False
        self.assertEqual(visible_conflicts(text, [mask])[1:], (2/3, False))

    def test_meeting_bonus_and_embedding_gradients(self):
        cfg = Config(steps=1)
        model = Decoder(cfg, initial_parameters(cfg), meeting_bias=1)
        with torch.no_grad():
            model.q.zero_()
        _, (step,) = model(["11MBMAM?"])
        self.assertEqual(step["scores"][0].nonzero().tolist(), [[4, 2], [6, 2], [6, 4]])
        self.assertEqual(step["support"][0, 6].nonzero().flatten().tolist(), [0, 2, 4])
        self.assertAlmostEqual(step["self_mass"][0, 6].item(), 1 / (2 + 2 * np.e))
        step["states"].square().sum().backward()
        self.assertTrue(model.embedding.grad[65].abs().sum() > 0)
        self.assertFalse(model.embedding.grad[66:78].any())

    def test_tied_predictions_cannot_separate_size_matched_graphs(self):
        cfg = Config()
        model = Decoder(cfg, initial_parameters(cfg), meeting_bias=0)
        texts = ["05ABBCCDDA?", "05ABBCCADE?"] * 4
        answers = np.array([1, 0] * 4)
        targets = torch.tensor(answers + 48)
        with torch.no_grad():
            model.head.copy_(model.embedding.T)
        bits, counts = evaluate_identity(model, texts, targets, texts, answers,
                                         np.arange(8).reshape(4, 2).T)
        self.assertEqual(bits.sum(), 4)
        self.assertEqual(counts["fit_correct"], 4)
        self.assertIn(counts["yes"], (0, 8))
        self.assertEqual(counts["mixed"], 0)
        self.assertEqual(json.loads(json.dumps(counts)), counts)

    @torch.no_grad()
    def test_identity_audit_uses_the_same_head_and_replays_fixed_donor_routes(self):
        cfg = Config()
        model = Decoder(cfg, initial_parameters(cfg), meeting_bias=1)
        model.head.copy_(model.embedding.T)
        texts = ["05ABBCCDDA?", "05ABBCCADE?"]
        answers = torch.tensor([1, 0])
        report, hits = audit_identity(model, texts, answers, [1, 0])
        self.assertEqual(json.loads(json.dumps(report)), report)
        early = Decoder(replace(cfg, steps=2), initial_parameters(cfg), meeting_bias=1)
        early.load_state_dict(model.state_dict())
        pred = early(texts)[0][:, 48:50].argmax(1)
        np.testing.assert_array_equal(hits["early"], pred == answers)
        for mode, stats in report.items():
            self.assertEqual(stats["correct"], int(hits[mode].sum()))
        self.assertEqual(report["frozen"]["turnover"], 0)
        self.assertGreater(report["forced"]["turnover"], 0)
        self.assertEqual(report["replay"]["off_path_changes"], 0)
        self.assertEqual(report["replay"]["constraint_coverage"],
                         report["adaptive"]["constraint_coverage"])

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

    @torch.no_grad()
    def test_force_change_swaps_only_when_the_winners_repeat(self):
        cfg = Config()
        model = Decoder(cfg, initial_parameters(cfg))
        model.q.zero_()
        texts = ["abcd", "abcdef", "abcdefghi"]
        _, steps = model(texts, force_change=True)
        for i, step in enumerate(steps):
            mask = step["support"]
            self.assertEqual(mask[1, 5].nonzero().flatten().tolist(), [0, 1, 2 + i % 2])
            self.assertEqual(mask[1].sum(1).tolist(), [0, 1, 2, 3, 3, 3, 0, 0, 0])
            self.assertFalse(mask.triu().any())
            self.assertTrue(torch.equal(step["states"][1, :6], step["states"][2, :6]))
            self.assertTrue(torch.equal(mask[0], steps[0]["support"][0]))
        for options in (dict(freeze=True), dict(replay=[s["support"] for s in steps])):
            with self.assertRaises(ValueError):
                model(texts, force_change=True, **options)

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
        flipped = (targets[:, 1:] != targets[:, :1]).reshape(-1, 8, 10)
        self.assertTrue((flipped == flipped[:, :1]).all())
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

    def test_identity_check_allows_only_consistent_zero_bonus_size_flips(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        raw = (examples / "identity.json").read_text()
        expected = json.loads(raw)
        _, views = next(named_splits(17, 4, joint=True))
        rows, _, held = grouped([row for row, _ in views])
        check = [r for r, h in zip(rows, held) if h]
        self.assertEqual(compare_identity(expected, raw, check), [])

        changed = json.loads(raw)
        bits = changed["repeat"]["tied"]["scores"]["shuffled"]["correct_bits"]
        row = bits[0]
        bits[0] = "".join(str(1-int(b)) if r["text"][:2] == "11" else b
                          for r, b in zip(check, row, strict=True))
        with self.assertRaisesRegex(AssertionError, "Unexpected"):
            compare_identity(expected, json.dumps(changed, indent=2) + "\n", check)
        count = sum(int(b) == r["label"] for b, r in zip(bits[0], check, strict=True))
        changed["repeat"]["runs"][0]["tied"]["shuffled"]["yes"] = count
        changes = compare_identity(expected, json.dumps(changed, indent=2) + "\n", check)
        self.assertEqual(changes, [(47, "shuffled", 264, count)])

        for bad in (row[:-1], "x" + row[1:], str(1-int(row[0])) + row[1:]):
            bits[0] = bad
            with self.assertRaises(AssertionError):
                compare_identity(expected, json.dumps(changed, indent=2) + "\n", check)
        for name in ("tied", "match"):
            bad = json.loads(raw)
            bad["runs"][0][name]["true"]["fit_correct"] += 1
            with self.assertRaisesRegex(AssertionError, "Unexpected"):
                compare_identity(expected, json.dumps(bad, indent=2) + "\n", check)

    def test_paired_reports_require_complete_measured_outcomes(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        raw = (examples / "paired-training.json").read_text()
        expected = json.loads(raw)
        hosts = json.loads((examples / "paired-hosts.json").read_text())
        _, views = next(named_splits(17, 4, joint=True))
        rows, _, held = grouped([row for row, _ in views])
        fit = [r for r, h in zip(rows, held) if not h]
        check = [r for r, h in zip(rows, held) if h]
        for digest, changes in hosts.items():
            report = reconstruct(expected, changes, fit, check)
            text = json.dumps(report, indent=2) + "\n"
            self.assertEqual(sha256(text.encode()).hexdigest(), digest)
            compare_paired(expected, text, fit, check)

        # Each count occurs on Linux, but this combination never did.
        counts, changed, summary, energy = [json.loads(raw) for _ in range(4)]
        counts["runs"][3].update(true_dense=540, shuffled_dense=536)
        bits = changed["dense_transfer"]["scores"]["true"]["correct_bits"]
        bits[3] = str(1 - int(bits[3][0])) + bits[3][1:]
        summary["training"]["mean_pp"] += 0.001
        energy["energy"] = "unknown"
        for actual in (counts, changed, summary, energy):
            with self.assertRaisesRegex(AssertionError, "Unverified"):
                compare_paired(expected, json.dumps(actual, indent=2) + "\n", fit, check)

    def test_dense_report_tolerance_excludes_gate_bits_and_intervals(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        mass = (examples / "match-mass.json").read_text()
        shift = (examples / "size-shift.json").read_text()
        for raw in (mass, shift):
            self.assertEqual(compare_mass(raw, raw), (0, 0))
        candidate = json.loads(mass)
        fit = candidate["repeat"]["runs"][0]["direct"]["shuffled"]
        fit["fit_ce"] += 5e-13
        candidate["runs"][0]["ablation"]["mean_match_mass"][0] += 1e-13
        self.assertEqual(compare_mass(mass, json.dumps(candidate, indent=2) + "\n")[0], 2)
        interval = candidate["direct_minus_zero"]["crossed_ci95_pp"]
        bits = candidate["zero"]["scores"]["true"]["correct_bits"]
        for field, key, bad in ((fit, "fit_ce", fit["fit_ce"] + 1e-11),
                                (fit, "fit_ce", float("nan")),
                                (fit, "below_limit", not fit["below_limit"]),
                                (interval, 0, interval[0] + 1e-13),
                                (bits, 0, bits[0][:-1])):
            original = field[key]
            field[key] = bad
            with self.assertRaises(AssertionError):
                compare_mass(mass, json.dumps(candidate, indent=2) + "\n")
            field[key] = original
        candidate = json.loads(shift)
        run = candidate["runs"][0]
        run["offsets"]["11"] += 1e-13
        self.assertEqual(compare_mass(shift, json.dumps(candidate, indent=2) + "\n")[0], 1)
        run["toward_offset"] += 1
        with self.assertRaises(AssertionError):
            compare_mass(shift, json.dumps(candidate, indent=2) + "\n")

    def test_tiny_report_requires_exact_discrete_values_and_bounded_drift(self):
        ref = dict(before=[Decimal("0.123456")], loss=Decimal("0.001"), correct=1)
        with patch("builtins.print") as changes:
            compare_tiny(ref, dict(before=[Decimal("0.123457")], loss=Decimal("0.002"), correct=1))
            self.assertEqual(changes.call_count, 2)
        for change in (dict(before=[Decimal("0.123458")]), dict(loss=Decimal("0.002001")),
                       dict(correct=True), dict(correct=0), dict(before=[]), dict(extra=0)):
            with self.assertRaises(AssertionError):
                compare_tiny(ref, ref | change)

    def test_two_answer_loss_updates_only_the_answer_columns(self):
        cfg = Config(steps=1)
        model = Decoder(cfg, initial_parameters(cfg))
        texts = ["05ABBCCDDA?", "05ABBCCADE?"]
        targets = torch.tensor([49, 48])
        with patch("rtt_train.validation.cross_entropy", wraps=torch.nn.functional.cross_entropy) as loss:
            train(model, texts, targets, binary_loss=True)
        self.assertEqual(loss.call_count, 2)
        for call in loss.call_args_list:
            logits, labels = call.args
            self.assertEqual(logits.shape, (2, 2))
            self.assertEqual(labels.tolist(), [1, 0])
        self.assertEqual(model.head.any(0).nonzero().flatten().tolist(), [48, 49])
        self.assertTrue(model.q.grad.abs().sum() > 0)
        with self.assertRaises(IndexError):
            train(model, texts, torch.tensor([47, 49]), binary_loss=True)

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
    def test_mass_replay_matches_numpy_and_recomputes_edited_diagonals(self):
        cfg = Config()
        model = Decoder(cfg, initial_parameters(cfg))
        texts = ["A", "abcdefg", "abcdefghi"]
        _, trace = model(texts)
        mass = [t["self_mass"] for t in trace]
        own = [t["support"] for t in trace]
        _, same = model(texts, replay=own, self_mass=mass)
        torch.testing.assert_close(same[-1]["states"], trace[-1]["states"], rtol=0, atol=1e-10)
        _, other = model(["B", "7654321", "765432198"])
        donor = [t["support"] for t in other]
        _, matched = model(texts, replay=donor, self_mass=mass)
        for step, target in zip(matched, mass):
            self.assertTrue(torch.equal(step["self_mass"], target))
            torch.testing.assert_close(step["states"][1, :7], step["states"][2, :7],
                                       rtol=0, atol=1e-10)
        for i, text in enumerate(texts):
            n = len(text)
            ref, _ = run(text, cfg, replay_routes=[m[i, :n, :n].numpy() for m in donor],
                         self_mass=[m[i, :n].numpy() for m in mass])
            np.testing.assert_allclose(matched[-1]["states"][i, :n], ref, rtol=0, atol=1e-10)
            self.assertFalse(matched[-1]["states"][i, n:].any())
        texts = ["05ABBCCDDA?", "05ABBCCADE?"]
        _, trace = model(texts)
        donor = [t["support"].flip(0) for t in trace]
        mass = [t["self_mass"] for t in trace]
        logits, steps = model(texts, replay=donor, self_mass=mass)
        audit = diagnostics(model, texts, torch.tensor([49, 48]), logits, steps,
                            replay=donor, self_mass=mass)
        obs = [measure(text, cfg, [d[i].numpy() for d in donor], policies=False)["mass_replay"]
               for i, text in enumerate(texts)]
        for key, value in summary(np.array(obs)).items():
            self.assertEqual(audit[key], value)

    @torch.no_grad()
    def test_mass_replay_rejects_invalid_targets(self):
        cfg = Config()
        model = Decoder(cfg, initial_parameters(cfg))
        _, trace = model(TEXTS)
        masks = [t["support"] for t in trace]
        mass = torch.stack([t["self_mass"] for t in trace])
        for donor, targets in ((None, mass), (masks, mass[:-1]), (masks, mass[:, :, :1])):
            with self.assertRaises(ValueError):
                model(TEXTS, replay=donor, self_mass=targets)
        for row, col, value in ((0, 0, 0.5), (0, 1, 0.1), (1, 2, -1), (1, 2, 2), (1, 2, np.nan)):
            bad = mass.clone()
            bad[0, row, col] = value
            with self.assertRaises(ValueError):
                model(TEXTS, replay=masks, self_mass=bad)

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
