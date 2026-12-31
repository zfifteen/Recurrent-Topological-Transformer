"""Regression tests for issues #1, #5, #6, #8, #9, #14 and #16."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from evaluation import (Evaluation, access, access_summary, common_witness,
                        donors, one_edit_labels)
from influence import measure
from naming import agreement, audit, shared_training
from power import intervals, pair_deltas
from presentations import compare as stress, reorient
import probe
import routing_comparison
from rtt import (Config, dependency_set, match_self_mass, prefix_topology, run)
from scheduling import family, feasible, parse, paths3


def fixture(split, texts):
    return [dict(text=t, family=family(*parse(t)), label=int(feasible(*parse(t))),
                 pair=split) for t in texts]


TRAIN = fixture("train", ["04ABBCCA?", "04ABBCCD?"])
VALID = fixture("validation", ["05ABBCCDDA?", "05ABBCCADE?"])


class ContractTests(unittest.TestCase):
    def test_capture_required_and_lengths_checked(self):
        text = TRAIN[0]["text"]
        with self.assertRaisesRegex(ValueError, "capture=True"):
            access(text, run(text)[1])
        trace = run(text, capture=True)[1]
        self.assertGreater(access(text, trace)["reachable_bytes"], 0)
        with self.assertRaisesRegex(ValueError, "length"):
            access("02AB?", trace)

    def test_bad_query_and_empty_prefix(self):
        for query in (True, False, 1.5, -4):
            with self.assertRaises(ValueError):
                dependency_set([np.zeros((3, 3), bool)], query)
        with self.assertRaises(ValueError):
            prefix_topology(np.zeros((0, 0), bool))

    def test_donor_errors_before_execution(self):
        metrics = Evaluation(TRAIN, VALID)
        for ids in (None, [0], [1, 0, 2, 2], [2, 3, 0, 1], [0, 1, 2, 3]):
            with self.assertRaisesRegex(ValueError, "donor|Donor"):
                probe.evaluate(TRAIN, VALID, Config(), metrics, mode="replay",
                               donor_ids=ids, routes=[None]*4 if ids else None)

    def test_seed_and_pair_contract(self):
        for compare in (probe.compare, routing_comparison.compare):
            self.assertEqual(compare(TRAIN, VALID, iter([17])), compare(TRAIN, VALID, [17]))
            with self.assertRaisesRegex(ValueError, "seeds"):
                compare(TRAIN, VALID, [])
            missing = [dict(r) for r in VALID]
            missing[0].pop("pair")
            with self.assertRaisesRegex(ValueError, "pair IDs"):
                compare(TRAIN, missing, [17])

    def test_renamed_family_cannot_hide_behind_new_metadata(self):
        disguised = [dict(TRAIN[0], pair="validation", family="other"),
                     dict(TRAIN[1], pair="validation")]
        with self.assertRaisesRegex(ValueError, "Family"):
            probe.compare(TRAIN, disguised, [17])

    def test_access_arithmetic(self):
        yes = dict(coverage=0.5, reachable_bytes=4, odd=False, norms=[(0, 0), (1, 0)])
        no = dict(coverage=1, reachable_bytes=6, odd=True, norms=[(0, 0), (3, 1)])
        records = [yes, no, yes, no]
        stats = access_summary(records, np.array([1, 0]))
        self.assertEqual(stats["infeasible"], 2)
        self.assertEqual(stats["certifiable_infeasible"], 2)
        self.assertEqual(stats["constraint_coverage"], 0.75)
        self.assertEqual(stats["mean_reachable_bytes"], 5)
        self.assertEqual(stats["triangle_ratio"], [None, 0.25])
        for block in (records[:3], []):
            with self.assertRaises(ValueError):
                access_summary(block, [1, 0])

    def test_shared_witness(self):
        metrics = Evaluation(TRAIN, VALID)
        a = dict(access=[dict(odd=False), dict(odd=True)], correct=np.array([1, 0]))
        b = dict(access=[dict(odd=False), dict(odd=True)], correct=np.array([0, 1]))
        self.assertEqual(common_witness(a, b, metrics),
                         dict(rows=1, by_cycle4={"0": 1}, left_correct=0, right_correct=1))
        b["access"][1]["odd"] = False
        self.assertEqual(common_witness(a, b, metrics)["rows"], 0)
        b["access"].pop()
        with self.assertRaises(ValueError):
            common_witness(a, b, metrics)

    def test_experiment_commands(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as data:
            for split, rows in [("train", TRAIN), ("validation", VALID)]:
                (Path(data) / f"{split}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
            for command in ("probe", "routing_comparison", "triangle_audit",
                            "presentations", "influence"):
                args = ["--pilot-only", "--workers", "1"] if command == "influence" else []
                out = subprocess.check_output([sys.executable, str(root / (command+".py")),
                                               "--data", data, *args], cwd=data, text=True)
                self.assertEqual(json.loads(out)["energy"], "unmeasured")


class ExperimentTests(unittest.TestCase):
    def test_fixed_mask_blocks_off_path_edits(self):
        text = "09FIFAEBHEEDDIEAAGCIGI?"
        cfg = Config(seed=17)
        x, trace = run(text, cfg, capture=True)
        masks = [t["support"] for t in trace]
        outside = np.flatnonzero(~dependency_set(masks)[2:-1]) + 2
        self.assertTrue(len(outside))
        for i in outside:
            edit = text[:i] + ("B" if text[i] == "A" else "A") + text[i+1:]
            y, _ = run(edit, cfg, replay_routes=masks)
            np.testing.assert_array_equal(x[-1], y[-1])
        audit = measure(text, cfg, masks, policies=False)
        self.assertEqual(audit["replay"][3], 0)
        self.assertGreater(audit["adaptive"][3], 0)

    def test_match_mass_with_recipient_ratios(self):
        mask = np.tri(3, k=-1, dtype=bool)
        scores = np.zeros((3, 3))
        scores[2, 0] = np.log(3)
        weights = match_self_mass(scores, mask, [1, .2, .6])
        np.testing.assert_allclose(weights, [[1, 0, 0], [.8, .2, 0], [.3, .1, .6]])
        with self.assertRaises(ValueError):
            match_self_mass(scores, mask, [1, .2, 1.1])

    def test_joint_paths_and_neighbors(self):
        self.assertEqual(paths3(*parse("04ABBCCD?")), 1)
        self.assertEqual(paths3(*parse("04ABBCCDDA?")), 4)
        self.assertEqual(paths3(*parse("03ABBCCA?")), 0)
        graphs = fixture("g", ["04ABBCCDDA?", "04ABBCCA?"])
        path = fixture("p", ["04ABBCCD?"])
        self.assertEqual(one_edit_labels(graphs, path)[path[0]["family"]], {1})
        self.assertEqual(one_edit_labels(path, graphs)[graphs[0]["family"]], {1})
        metrics = Evaluation(TRAIN, VALID)
        report = metrics.score(np.ones(2))
        self.assertIsNone(report["joint_balanced_pct"])
        self.assertNotIn("raw_pct", report["strata"]["disconnected"])

    def test_orientation_preserves_graph(self):
        for old, new in zip(VALID, reorient(VALID, 1801)):
            self.assertEqual(old["family"], family(*parse(new["text"])))
            self.assertEqual(old["pair"], new["pair"])
        result = stress(TRAIN, VALID, seeds=[17], orientations=[1801])
        self.assertEqual(result["results"]["replay"]["prediction_flip_pct"]["original"], 0)

    def test_orientation_rejects_changes_beyond_endpoint_order(self):
        for change in (dict(text=VALID[1]["text"]), dict(text="05BCABCDDA?"),
                       dict(label=0), dict(pair="changed")):
            altered = [dict(VALID[0], **change), VALID[1]]
            with self.subTest(change=change), patch("presentations.reorient", return_value=altered):
                with self.assertRaisesRegex(ValueError, "orientation"):
                    stress(TRAIN, VALID, seeds=[17], orientations=[1801])

    def test_renaming_preserves_vertex_identity_at_every_byte(self):
        row = TRAIN[1]
        stats = audit([row], ["04DCCBBA?"])
        self.assertEqual(stats["graphs_per_family"], {1: 1})
        # Reversing just the middle edge preserves both graph and label.
        with self.assertRaisesRegex(ValueError, "bijection"):
            audit([row], ["04ABCBCD?"])
        with self.assertRaisesRegex(ValueError, "label"):
            audit([dict(row, label=0)], [row["text"]])

    def test_chance_agreement_counts_pairs_of_views(self):
        rows = TRAIN * 4
        # Two yes votes on each family. Four of six view pairs disagree.
        stats, value, draws = agreement(rows, [[1, 0, 1, 0, 0, 1, 0, 1]])
        self.assertEqual((stats["mixed"], stats["minimum_changes"]), (2, 4))
        self.assertEqual(stats["expected_mixed"], 1.75)
        self.assertAlmostEqual(value, -1/3)
        np.testing.assert_allclose(draws, value)
        self.assertEqual(agreement(rows, [[1]*8])[1], 1)
        with self.assertRaisesRegex(ValueError, "undefined"):
            agreement(rows, [[1, 0]*4])
        with self.assertRaisesRegex(ValueError, "quartets"):
            agreement(rows[:-1], [[1]*7])
        with self.assertRaisesRegex(ValueError, "correctness"):
            agreement(rows, [[1]*7 + [2]])

    def test_joint_benchmark(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as target:
            data = Path(target)
            report = json.loads(subprocess.check_output(
                [sys.executable, str(root / "scheduling.py"), "--joint", "--output", target],
                text=True))
            self.assertEqual(report, json.loads((root / "examples/joint-manifest.json").read_text()))
            train = list(map(json.loads, (data / "train.jsonl").read_text().splitlines()))
            validation = list(map(json.loads, (data / "validation.jsonl").read_text().splitlines()))
            trained = json.loads((root / "examples/trained-routing.json").read_text())
            metrics = Evaluation(train, validation)
            self.assertEqual(trained["donors"], donors(validation))
            hits = {}
            for mode, scores in trained["scores"].items():
                hits[mode] = np.array([list(map(int, row)) for row in scores["correct_bits"]])
                self.assertEqual(hits[mode].shape, (10, 424))
                self.assertTrue(np.isin(hits[mode], [0, 1]).all())
                values = 100 * (hits[mode] @ metrics.joint_weights)
                np.testing.assert_allclose(values, scores["by_seed_pct"], atol=0.00051)
                self.assertAlmostEqual(values.mean(), scores["joint_balanced_pct"], delta=0.00051)
            for mode in ("frozen", "replay"):
                delta = hits["adaptive"] - hits[mode]
                stats = intervals(*pair_deltas(delta, validation, metrics))
                self.assertEqual(stats, trained["adaptive_minus"][mode])
                self.assertAlmostEqual(stats["mean_pp"], 100 * (delta @ metrics.joint_weights).mean(),
                                       delta=0.00051)
            replay = json.loads((root / "examples/trained-replay.json").read_text())
            for mode in ("adaptive", "replay"):
                self.assertEqual(replay["scores"]["unrestricted"][mode],
                                 {k: v for k, v in trained["scores"][mode].items()
                                  if k != "by_seed_pct"})
            for readout, scores in replay["scores"].items():
                self.check_label_contrasts(validation, metrics, scores,
                                           replay["adaptive_minus"][readout], "adaptive")

            # Reconstruct the internal split directly from the pinned file order.
            pairs = list(dict.fromkeys(r["pair"] for r in train))
            held = set(pairs[4::5])
            fit = [r for r in train if r["pair"] not in held]
            check = [r for pair in pairs[4::5] for r in train if r["pair"] == pair]
            self.assertEqual((len(fit), len(check)), (1072, 264))
            inner = Evaluation(fit, check)
            labels = json.loads((root / "examples/paired-training.json").read_text())
            for key in ("transfer", "dense_transfer"):
                report = labels[key]
                self.check_label_contrasts(check, inner, report["scores"],
                                           {"shuffled": report["true_minus_shuffled"]}, "true")

            objective = json.loads((root / "examples/objective.json").read_text())
            self.assertEqual(objective["full"], labels["transfer"])
            self.check_objective(check, inner, objective, 37)
            self.check_objective(check, inner, objective["repeat"], 47)

            identity = json.loads((root / "examples/identity.json").read_text())
            policies = json.loads((root / "examples/identity-routes.json").read_text())
            self.assertEqual(policies["donors"], donors(check))
            self.check_identity(check, inner, objective, identity, policies)
            self.check_identity(check, inner, objective["repeat"], identity["repeat"], policies["repeat"])

            visibility = json.loads((root / "examples/visibility.json").read_text())
            prior = visibility["k6_endpoint"]["runs"]
            self.assertEqual([r["seed"] for r in prior], list(range(37, 57)))
            for name in ("k6_endpoint", "k6_preceding"):
                arm = visibility[name]
                hits = np.tile(inner.y, (20, 1))
                for hit, run in zip(hits, arm["runs"], strict=True):
                    self.assertFalse(hit[run["odd_ids"]].any())
                    hit[run["odd_ids"]] = 1
                self.assertEqual(inner.score(hits)["joint_balanced_pct"], arm["joint_pct"])
                self.assertEqual(intervals(*pair_deltas(hits - inner.y, check, inner)), arm["over_always_yes"])
                self.assertGreaterEqual(arm["joint_pct"], 55)
            links = json.loads((root / "examples/conflict-links.json").read_text())
            interventions = json.loads((root / "examples/conflict-routes.json").read_text())
            self.assertEqual(interventions["donors"], donors(check))
            self.check_links(check, inner, links, interventions, prior[:10])
            self.check_links(check, inner, links["repeat"], interventions["repeat"], prior[10:])

            shared = json.loads((root / "examples/shared.json").read_text())
            renamed, stats = shared_training(train)
            self.assertEqual(json.loads(json.dumps(stats)), shared["audit"])
            self.assertEqual(stats["first"]["graphs_per_family"], {4: 334})
            self.assertEqual(stats["shared"]["graphs_per_family"], {1: 334})
            self.assertEqual(stats["shared"]["duplicates"], 0)
            self.assertEqual(sum(r == t for r, t in zip(train, renamed)), 334)
            self.check_shared(check, inner, objective, shared, 480, 650)
            self.check_shared(check, inner, objective["repeat"], shared["repeat"], 495, 696)

            routes = json.loads((root / "examples/name-routes.json").read_text())
            self.assertEqual(routes["donors"], donors(check))
            self.check_name_routes(check, inner, objective, shared, routes)
            self.check_name_routes(check, inner, objective["repeat"], shared["repeat"], routes["repeat"])

            # Equal weight on 1240/2480 and 81/160 gives exactly 50.3125%.
            # Rounding to nearest even must not depend on BLAS.
            sparse = labels["transfer"]["scores"]["true"]
            self.assertEqual(sparse["cycle4_balanced_pct"], 50.312)

            for split in ("validation", "test", "larger"):
                rows = list(map(json.loads, (data / (split + ".jsonl")).read_text().splitlines()))
                metrics = Evaluation(train, rows)
                control = probe.local_control(train, metrics)
                self.assertEqual(control["raw_pct"], 50)
                self.assertEqual(control["joint_balanced_pct"], 50)
                self.assertEqual(control["joint_rows_per_seed"], len(rows))
                self.assertEqual(list(metrics.neighbors), sorted(metrics.neighbors))
                self.assertFalse(any(metrics.neighbors.values()))
                self.assertGreaterEqual(len(metrics.neighbors), 60)

    def check_identity(self, rows, metrics, original, identity, routes):
        seeds = [r["seed"] for r in original["runs"]]
        self.assertEqual([r["seed"] for r in identity["runs"]], seeds)
        self.assertEqual([r["seed"] for r in routes["runs"]], seeds)
        families = np.argsort(metrics.families).reshape(-1, 4)
        true = {}
        for name in ("tied", "match"):
            arm = identity[name]
            hits = self.check_label_contrasts(
                rows, metrics, arm["scores"], {"shuffled": arm["true_minus_shuffled"]}, "true")
            true[name] = hits["true"]
            for labels, bits in hits.items():
                predictions = bits == metrics.y
                counts = [r[name][labels] for r in identity["runs"]]
                self.assertEqual(predictions.sum(1).tolist(), [r["yes"] for r in counts])
                yes = predictions[:, families].sum(-1)
                self.assertEqual(((yes > 0) & (yes < 4)).sum(1).tolist(), [r["mixed"] for r in counts])
                if name == "tied":
                    self.assertTrue((bits.reshape(10, -1, 8).sum(-1) == 4).all())
                    self.assertEqual([r["fit_correct"] for r in counts], [536] * 10)
        true["original"] = np.array([list(map(int, b)) for b in
                                     original["binary"]["scores"]["true"]["correct_bits"]])
        for control in ("tied", "original"):
            delta = true["match"] - true[control]
            self.assertEqual(intervals(*pair_deltas(delta, rows, metrics)), identity["match_minus"][control])
        self.check_interventions(rows, metrics, routes, true["match"])

    def check_links(self, rows, metrics, report, routes, prior):
        self.assertEqual([r["seed"] for r in report["runs"]], [r["seed"] for r in prior])
        self.assertEqual([r["seed"] for r in routes["runs"]], [r["seed"] for r in prior])
        sizes = np.array([r["text"][:2] for r in rows])
        true = {}
        for name in ("endpoint", "preceding", "dense"):
            arm = report[name]
            hits = self.check_label_contrasts(
                rows, metrics, arm["scores"], {"shuffled": arm["true_minus_shuffled"]}, "true")
            true[name] = hits["true"]
            for target, bits in hits.items():
                for pred, run in zip(bits == metrics.y, report["runs"], strict=True):
                    stats = run[name][target]
                    self.assertEqual(stats["yes"], int(pred.sum()))
                    self.assertEqual(stats["size_only"], all(
                        len(set(pred[sizes == n])) == 1 for n in ("11", "12")))
                    visible = stats["visible"]
                    odd = visible["odd_ids"]
                    self.assertEqual(odd, sorted(set(odd)))
                    self.assertFalse(metrics.y[odd].any())
                    solver = metrics.y.copy()
                    solver[odd] = 1
                    self.assertEqual(visible["joint_pct"], metrics.score(solver)["joint_balanced_pct"])
                    if name == "dense":
                        self.assertTrue(solver.all())
                        self.assertEqual(visible["coverage"], 1)
        delta = true["endpoint"] - true["preceding"]
        self.assertEqual(intervals(*pair_deltas(delta, rows, metrics)), report["endpoint_minus_preceding"])
        self.check_interventions(rows, metrics, routes, true["endpoint"])
        for old, run, audit in zip(prior, report["runs"], routes["runs"], strict=True):
            for stage, stats in (("before", old), ("after", run["endpoint"]["true"]["visible"])):
                adaptive = audit[stage]["adaptive"]
                self.assertEqual(adaptive["odd_ids"], stats["odd_ids"])
                self.assertEqual(adaptive["constraint_coverage"], stats["coverage"])

    def check_interventions(self, rows, metrics, routes, expected):
        hits = self.check_label_contrasts(
            rows, metrics, routes["scores"], routes["adaptive_minus"], "adaptive")
        np.testing.assert_array_equal(hits["adaptive"], expected)
        for i, run in enumerate(routes["runs"]):
            for stage in ("before", "after"):
                audit = run[stage]
                self.assertEqual(audit["adaptive"]["constraint_coverage"], audit["replay"]["constraint_coverage"])
                self.assertEqual(audit["replay"]["off_path_changes"], 0)
                self.assertEqual(audit["frozen"]["turnover"], 0)
                for name, stats in audit.items():
                    bits = hits[name][i] if stage == "after" else 1 - metrics.y
                    self.assertEqual(stats["correct"], bits.sum())
                    if name != "adaptive":
                        ids = sorted(set(stats["odd_ids"]) & set(audit["adaptive"]["odd_ids"]))
                        adaptive = hits["adaptive"][i] if stage == "after" else 1 - metrics.y
                        self.assertEqual(stats["common"], dict(rows=len(ids), adaptive=adaptive[ids].sum(),
                                                               control=bits[ids].sum()))

    def check_shared(self, rows, metrics, original, result, mixed, minimum):
        report = result["shared"]
        hits = self.check_label_contrasts(
            rows, metrics, report["scores"], {"shuffled": report["true_minus_shuffled"]}, "true")
        old = {}
        for loss in ("full", "binary"):
            for arm, score in original[loss]["scores"].items():
                bits = np.array([list(map(int, b)) for b in score["correct_bits"]])
                old[loss + "_" + arm] = bits
        fixed = result["fixed_weights"]
        bits = np.array([list(map(int, b)) for b in fixed["correct_bits"]])
        self.assertEqual(metrics.score(bits), {k: v for k, v in fixed.items()
                                               if k not in ("correct_bits", "minus_original")})
        self.assertEqual((bits != old["binary_true"]).sum(1).tolist(),
                         [r["flips"] for r in result["runs"]])
        true, shuffled = hits["true"] - old["binary_true"], hits["shuffled"] - old["binary_shuffled"]
        for delta, expected in [(true, result["shared_minus_original"]),
                                (true - shuffled, result["label_interaction"]),
                                (bits - old["binary_true"], fixed["minus_original"])]:
            self.assertEqual(intervals(*pair_deltas(delta, rows, metrics)), expected)
        estimates = {}
        for name, matrix in dict(old, fixed_weights=bits, shared_true=hits["true"],
                                 shared_shuffled=hits["shuffled"]).items():
            stats, value, draws = agreement(rows, matrix)
            self.assertEqual(stats, result["agreement"][name])
            estimates[name] = value, draws
        for name, left, right in (("true", "shared_true", "binary_true"),
                                  ("shuffled", "shared_shuffled", "binary_shuffled"),
                                  ("fixed_weights", "fixed_weights", "binary_true"),
                                  ("original_labels", "binary_true", "binary_shuffled"),
                                  ("shared_labels", "shared_true", "shared_shuffled")):
            a, x = estimates[left]
            b, y = estimates[right]
            interval = np.percentile(x-y, [2.5, 97.5]).round(4).tolist()
            self.assertEqual(result["agreement_change"][name],
                             dict(delta=round(a-b, 4), crossed_ci95=interval))
        binary = result["agreement"]["binary_true"]
        self.assertEqual((binary["mixed"], binary["minimum_changes"]), (mixed, minimum))

    def check_name_routes(self, rows, metrics, objective, shared, report):
        hits = self.check_label_contrasts(
            rows, metrics, report["scores"], report["adaptive_minus"], "adaptive")
        self.assertEqual(report["scores"]["adaptive"]["correct_bits"],
                         shared["fixed_weights"]["correct_bits"])
        original = np.array([list(map(int, s))
                             for s in objective["binary"]["scores"]["true"]["correct_bits"]])
        fresh = hits["adaptive"] != original
        kept = hits["original_masks"] != original
        reduction = fresh.astype(int) - kept.astype(int)
        self.assertEqual(intervals(*pair_deltas(reduction, rows, metrics)), report["flip_reduction"])
        for i, run in enumerate(report["runs"]):
            self.assertEqual(run["seed"], shared["runs"][i]["seed"])
            self.assertEqual(run["prevented"], (reduction[i] == 1).sum())
            self.assertEqual(run["induced"], (reduction[i] == -1).sum())
            self.assertEqual(run["persistent"], (fresh[i] & kept[i]).sum())
            for mode in hits:
                self.assertEqual(run["after"][mode]["correct"], hits[mode][i].sum())
            for stage in ("before", "after"):
                audit = run[stage]
                self.assertEqual(audit["adaptive"]["constraint_coverage"],
                                 audit["donor"]["constraint_coverage"])
                self.assertEqual(audit["frozen"]["turnover"], 0)
                self.assertEqual(audit["original_masks"]["off_path_changes"], 0)
                self.assertEqual(audit["donor"]["off_path_changes"], 0)

    def check_objective(self, rows, metrics, report, first_seed):
        self.assertEqual([r["seed"] for r in report["runs"]], list(range(first_seed, first_seed+10)))
        hits = {}
        for name in ("full", "binary"):
            arm = report[name]
            self.assertEqual((arm["fit_rows"], arm["check_rows"]), (1072, 264))
            hits[name] = self.check_label_contrasts(
                rows, metrics, arm["scores"], {"shuffled": arm["true_minus_shuffled"]}, "true")
            for targets, correct in hits[name].items():
                # With binary answers, a yes is a hit on label 1 or a miss on label 0.
                yes = (correct == metrics.y).sum(axis=1)
                self.assertEqual(yes.tolist(), [r[name][targets]["yes"] for r in report["runs"]])
        true = hits["binary"]["true"] - hits["full"]["true"]
        shuffled = hits["binary"]["shuffled"] - hits["full"]["shuffled"]
        self.assertEqual(intervals(*pair_deltas(true, rows, metrics)), report["binary_minus_full"])
        self.assertEqual(intervals(*pair_deltas(true - shuffled, rows, metrics)),
                         report["label_interaction"])

    def check_label_contrasts(self, rows, metrics, scores, contrasts, baseline):
        hits = {}
        for mode, score in scores.items():
            bits = np.array([list(map(int, row)) for row in score["correct_bits"]])
            self.assertEqual(bits.shape, (10, len(rows)))
            self.assertTrue(np.isin(bits, [0, 1]).all())
            self.assertEqual(metrics.score(bits), {k: v for k, v in score.items() if k != "correct_bits"})
            hits[mode] = bits
        for mode, expected in contrasts.items():
            difference = hits[baseline] - hits[mode]
            self.assertEqual(intervals(*pair_deltas(difference, rows, metrics)), expected)
        return hits

    def test_row_hash_in_manifest(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as target:
            data = Path(target)
            report = json.loads(subprocess.check_output(
                [sys.executable, str(root / "scheduling.py"), "--output", target], text=True))
            for split in ("train", "validation", "test", "larger"):
                content = (data / (split + ".jsonl")).read_bytes()
                self.assertEqual(report["jsonl_sha256"][split], sha256(content).hexdigest())


class ReportTests(unittest.TestCase):
    def test_saved_diagnostics_align_with_readouts(self):
        root = Path(__file__).resolve().parents[1] / "examples"

        def load(name):
            return json.loads((root / (name + ".json")).read_text())

        for prefix, pilot in [("", "routing-pilot"), ("joint-", "joint-pilot")]:
            report = load(pilot)
            labels = report["one_edit_training_labels"]
            self.assertEqual(list(labels), sorted(labels))
            edits = load(prefix + "influence")
            self.assertEqual(edits["validation"], report["validation"])
            self.assertEqual(edits["seeds"], sorted({r["seed"] for r in report["correct"]}))
            for gain, modes in report["by_gain"].items():
                if not prefix:
                    policies = load("routing-comparison")["by_gain"][gain]
                    self.assertEqual(modes["adaptive"]["raw_pct"], policies["score"]["raw_pct"])
                    modes.update({k: policies[k] for k in ("swap", "expand")})
                data = edits["by_gain"][gain]
                self.assertEqual(set(modes), set(data))
                for key, record in modes.items():
                    self.assertEqual(record["constraint_coverage"], data[key]["constraint_coverage"])
                    if not prefix and gain == "1":
                        original = load("presentations")["results"][key]["accuracy_pct"]["original"]
                        self.assertEqual(original, record["raw_pct"])
                self.assertEqual(data["replay"]["off_path_changes"], 0)
                for field in ("self_final", "self_except_first"):
                    self.assertEqual(modes["adaptive"][field], modes["mass_replay"][field])
