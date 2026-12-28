"""Causal message paths, matched sampling and benchmark controls."""
from itertools import combinations
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from evaluation import access, balanced_weights, deletion_bucket, donors
from probe import compare, paired_summary, parity_feature, permuted_labels
import rtt
import scheduling as s
from triangle_audit import query_triangles


class PathTests(unittest.TestCase):
    def test_time_order_and_residual(self):
        early = np.zeros((5, 5), bool)
        late = np.zeros_like(early)
        early[3, 1] = early[4, 2] = late[4, 3] = True
        late[3, 0] = True  # Same pass as 4 reading 3, hence too late.
        np.testing.assert_array_equal(rtt.dependency_set([early, late]), [0, 1, 1, 1, 1])
        np.testing.assert_array_equal(rtt.dependency_set([late, early]), [0, 0, 1, 1, 1])
        np.testing.assert_array_equal(rtt.dependency_set([early, late], 3), [1, 1, 0, 1, 0])

    def test_odd_cycle_needs_both_endpoints(self):
        text = "03ABBCCA?"
        m = np.tri(len(text), k=-1, dtype=bool)
        trace = [dict(support=m, ordinary_norm=1, triangle_norm=0)]
        self.assertTrue(access(text, trace)["odd"])
        m[-1, 3] = False
        self.assertFalse(access(text, trace)["odd"])
        self.assertEqual(access(text, trace)["coverage"], 2 / 3)

    def test_access_requires_captured_trace(self):
        text = "03ABBCCA?"
        _, trace = rtt.run(text)
        with self.assertRaisesRegex(ValueError, "capture=True"):
            access(text, trace)

    def test_access_accepts_captured_trace(self):
        text = "03ABBCCA?"
        _, trace = rtt.run(text, rtt.Config(k=0), capture=True)
        result = access(text, trace)
        self.assertEqual(result["reachable_bytes"], len(text))
        self.assertEqual(result["coverage"], 1.0)
        self.assertTrue(result["odd"])
        self.assertEqual(result["norms"],
                         [(t["ordinary_norm"], t["triangle_norm"]) for t in trace])

    def test_access_rejects_missing_fields_in_later_step(self):
        text = "03ABBCCA?"
        _, trace = rtt.run(text, capture=True)
        for field in ("support", "ordinary_norm", "triangle_norm"):
            with self.subTest(field=field):
                incomplete = [dict(step) for step in trace]
                del incomplete[-1][field]
                with self.assertRaisesRegex(ValueError, "capture=True"):
                    access(text, incomplete)

    def test_replay_reweights_and_preserves_recipient_states_on_own_routes(self):
        x, trace = rtt.run("abcdefghi", capture=True)
        masks = [t["support"] for t in trace]
        y, replay = rtt.run("abcdefghi", replay_routes=masks, diagnostics="edges")
        np.testing.assert_array_equal(x, y)
        self.assertNotIn("beta1", replay[0])
        for text in ("abcd", "abcdefghi"):
            with self.assertRaises(ValueError):
                rtt.run(text, replay_routes=masks, freeze_routes=True)
        other, _ = rtt.run("123456789", replay_routes=masks)
        self.assertFalse(np.array_equal(other, x))
        with self.assertRaises(ValueError):
            rtt.run("abcd", replay_routes=masks)
        with self.assertRaises(ValueError):
            rtt.run("abcdefghi", replay_routes=masks[:-1])
        for i, j in [(0, 1), (1, 0)]:
            invalid = [m.copy() for m in masks]
            invalid[0][i, j] ^= True
            with self.assertRaises(ValueError):
                rtt.run("abcdefghi", replay_routes=invalid)

    def test_cached_topology_still_runs_selector(self):
        with patch("rtt.topology", wraps=rtt.topology) as diagnostic, \
             patch("rtt.select_support", wraps=rtt.select_support) as select:
            x, trace = rtt.run("abcdefghi", freeze_routes=True)
            self.assertEqual((diagnostic.call_count, select.call_count), (1, 4))
        mask = rtt.run("abcdefghi", capture=True)[1][0]["support"]
        self.assertEqual(trace, [dict(step=i, changed_edges=0 if i > 1 else None,
                                      **rtt.topology(mask)) for i in range(1, 5)])
        np.testing.assert_array_equal(x, rtt.run("abcdefghi", replay_routes=[mask]*4)[0])

    def test_prefix_topology_norms_and_query(self):
        a, ta = rtt.run("abcdefghi", capture=True)
        b, tb = rtt.run("abcdefghiXYZ", capture=True)
        np.testing.assert_allclose(a, b[:9], atol=1e-12)
        for t, u in zip(ta, tb):
            m = t["support"]
            prefix = rtt.prefix_topology(m)
            self.assertEqual(prefix[-1], rtt.topology(m))
            self.assertEqual(prefix, rtt.prefix_topology(u["support"])[:9])
            self.assertEqual(query_triangles(m, 4), query_triangles(m[:5, :5]))
        off, trace = rtt.run("abcdefghi", rtt.Config(gain=0), capture=True)
        self.assertEqual(trace[0]["triangle_ratio"], ta[0]["triangle_ratio"])
        np.testing.assert_array_equal(off, rtt.run("abcdefghi", rtt.Config(gain=0))[0])

    def test_validation_and_self_link(self):
        for scores in (np.zeros((2, 3)), np.array([[np.nan]]), np.ones(3)):
            with self.assertRaises(ValueError):
                rtt.route(scores, 3)
            with self.assertRaises(ValueError):
                rtt.attention_weights(scores, np.zeros((2, 2), bool))
        with self.assertRaises(ValueError):
            rtt.Config(width=3.5)
        m, weights = rtt.route(np.zeros((5, 5)), 3)
        self.assertFalse(m.diagonal().any())
        np.testing.assert_array_equal((weights > 0).sum(1), [1, 2, 3, 4, 4])

    def test_saved_reference_traces(self):
        for name, cfg in [("sparse", rtt.Config()), ("dense", rtt.Config(k=0)),
                          ("pairwise", rtt.Config(gain=0))]:
            path = Path(__file__).resolve().parents[1] / "examples" / (name + ".json")
            expected = json.loads(path.read_text())
            self.assertEqual(rtt.run("A implies B. B implies C. A?", cfg)[1], expected["trace"])


class BenchmarkTests(unittest.TestCase):
    def test_squares_with_and_without_chords(self):
        self.assertEqual(s.cycle4(4, [(0, 1), (1, 2), (2, 3), (3, 0)]), 1)
        self.assertEqual(s.cycle4(4, list(combinations(range(4), 2))), 3)
        self.assertEqual(s.cycle4(5, [(i, (i+1) % 5) for i in range(5)]), 0)

    def test_balance_excludes_single_class_counts(self):
        y = np.array([0, 0, 1, 0, 1, 1])
        counts = np.array([0, 0, 0, 1, 1, 2])
        w = balanced_weights(counts, y)
        np.testing.assert_allclose(w, [.125, .125, .25, .25, .25, 0])
        self.assertEqual(w @ ((counts == 1) == y), .5)
        self.assertFalse(balanced_weights(y, y).any())

    def test_deletion_and_parity(self):
        n, edges = s.parse("04ABBCCDDA?")
        self.assertEqual(deletion_bucket(n, edges, {s.family(n, edges[:2])}), "2")
        self.assertEqual(deletion_bucket(n, edges, {s.family(n, edges[1:])}), "1")
        self.assertEqual(parity_feature("04ABBCCDDA?"), [0])
        self.assertEqual(parity_feature("07ABCDEFEGFG?"), [1])

    def test_pair_bootstrap(self):
        rows = [dict(family=f, pair=p) for f, p in zip("aabbccdd", "00001111")]
        result = paired_summary([[1, 1, -1, -1, 1, 1, -1, -1]], rows)
        self.assertEqual(result["pair_ci95_pp"], [0, 0])
        self.assertEqual(result["seed_pair_ci95_pp"], [0, 0])
        self.assertNotEqual(result["family_ci95_pp"], [0, 0])

    def test_donors_and_permutation(self):
        rows = [dict(text="x"*i, family=str(i)+f, pair=str(i), label=int(f == "a"))
                for i in (1, 2) for f in "aabb"]
        ids = donors(rows)
        self.assertEqual(sorted(ids), list(range(len(rows))))
        for i, j in enumerate(ids):
            self.assertEqual(rows[i]["text"], rows[j]["text"])
            self.assertNotEqual(rows[i]["family"], rows[j]["family"])
        with self.assertRaises(ValueError):
            donors(rows[:2])
        y = permuted_labels(rows)
        np.testing.assert_array_equal(y[0], y[1])
        np.testing.assert_array_equal(y[2], 1-y[0])

    def test_small_pilot(self):
        def rows(split, texts):
            return [dict(text=t, family=s.family(*s.parse(t)), pair=split,
                         label=int(s.feasible(*s.parse(t)))) for t in texts]
        train = rows("a", ["04ABBCCA?", "04ABBCCD?"])
        valid = rows("b", ["05ABBCCDDA?", "05ABBCCADE?"])
        result = compare(train, valid, seeds=[17])
        self.assertEqual(result["parity_control"]["raw_pct"], 100)
        for by_mode in result["by_gain"].values():
            self.assertEqual(by_mode["adaptive"]["constraint_coverage"],
                             by_mode["replay"]["constraint_coverage"])
