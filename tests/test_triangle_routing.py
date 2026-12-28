import json
from pathlib import Path
import unittest

import numpy as np

from routing_comparison import compare
from rtt import POLICIES, Config, run, select_support, topology, triangle_messages
from scheduling import family, parse
from triangle_audit import measure, query_triangles


class TriangleRoutingTests(unittest.TestCase):
    def test_known_missing_triangle(self):
        # Queries 3, 4 and 5 all read 0, 1, 2. Query 6 prefers 3, 4, 5.
        scores = np.zeros((7, 7))
        scores[6, :6] = [0, 2, 1, 5, 4, 3]
        for policy, keys, triangles in [
            ("score", [3, 4, 5], 0), ("swap", [1, 3, 4], 2),
            ("expand", [1, 3, 4, 5], 3)
        ]:
            m = select_support(scores, 3, policy)
            np.testing.assert_array_equal(np.flatnonzero(m[-1]), keys)
            self.assertEqual(query_triangles(m), triangles)
            # Unit weights and values give one contribution per closed pair.
            message = triangle_messages(m, m.astype(float), np.ones((7, 1)))
            self.assertEqual(message[-1, 0], triangles)

    def test_prefix_budget_and_closure(self):
        scores = np.random.default_rng(71).normal(size=(27, 27))
        for k in (0, 1, 2, 3, 8, 30):
            base = select_support(scores, k)
            for policy in POLICIES:
                m = select_support(scores, k, policy)
                np.testing.assert_array_equal(m[:11, :11], select_support(scores[:11, :11], k, policy))
                self.assertFalse(np.triu(m).any())
                counts = [query_triangles(m[:i, :i]) for i in range(1, len(m) + 1)]
                self.assertEqual(sum(counts), topology(m)["triangles"])
                if k in (0, 1) or k >= len(m):
                    np.testing.assert_array_equal(base, m)
                if policy != "score" and k >= 2:
                    self.assertTrue(all(counts[2:]))
                if policy == "expand":
                    self.assertTrue((m | ~base).all())
                    self.assertTrue((m.sum(1) - base.sum(1) <= 1).all())
                else:
                    np.testing.assert_array_equal(m.sum(1), base.sum(1))

    def test_prefix_states_and_frozen_routes(self):
        for policy in POLICIES:
            a, trace = run("0123456789", policy=policy, freeze_routes=True)
            b, _ = run("0123456789ABC", policy=policy, freeze_routes=True)
            np.testing.assert_allclose(a, b[:10], atol=1e-12)
            self.assertTrue(all(t["changed_edges"] == 0 for t in trace[1:]))
            c, _ = run("0123456789", policy=policy)
            d, _ = run("0123456789ABC", policy=policy)
            np.testing.assert_allclose(c, d[:10], atol=1e-12)

    def test_two_key_swap_fills_all_loops(self):
        for seed in range(5):
            scores = np.random.default_rng(seed).normal(size=(32, 32))
            m = select_support(scores, 2, "swap")
            self.assertEqual(topology(m)["beta1"], 0)

    def test_invalid_policy(self):
        with self.assertRaises(ValueError):
            select_support(np.zeros((1, 1)), 3, "unknown")

    def test_audit_against_trace(self):
        text = "09FIFAEBHEEDDIEAAGCIGI?"
        result = measure([text], 17)
        for policy in POLICIES:
            cfg = Config(steps=1)
            full = run(text, cfg, policy=policy)[1][0]
            prefix = run(text[:-1], cfg, policy=policy)[1][0]
            self.assertEqual(result[policy]["mean_triangles"], full["triangles"] - prefix["triangles"])
            self.assertEqual(result[policy]["edges_all_positions"], full["edges"])

    def test_comparison_smoke_and_leakage(self):
        path = Path(__file__).resolve().parents[1] / "examples/scheduling-pair.jsonl"
        train = [json.loads(line) for line in path.read_text().splitlines()]
        with self.assertRaises(ValueError):
            compare(train, train, seeds=[17])
        train = [dict(r, pair="illustrative") for r in train]
        validation = [dict(text=t, family=family(*parse(t)), pair="val", label=y)
                      for t, y in [("03ABBC?", 1), ("03ABBCCA?", 0)]]
        report = compare(train, validation, seeds=[17])
        for results in report["by_gain"].values():
            self.assertEqual(results["score"]["edges_by_seed"], results["swap"]["edges_by_seed"])
            self.assertEqual(len(results["expand"]["correct_by_seed"]), 1)


if __name__ == "__main__":
    unittest.main()
