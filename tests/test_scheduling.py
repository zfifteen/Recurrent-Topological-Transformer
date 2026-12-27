import json
from itertools import combinations, permutations
from pathlib import Path
import unittest

import scheduling as s


class SolverTests(unittest.TestCase):
    def test_all_simple_graphs_through_five(self):
        counts = s.cross_check()
        self.assertEqual(sum(c["graphs"] for c in counts.values()), 1100)
        self.assertEqual([c["feasible"] for c in counts.values()], [1, 1, 2, 7, 41, 376])

    def test_disconnected_odd_cycle(self):
        graph = [(0, 1), (2, 3), (3, 4), (4, 2)]
        self.assertFalse(s.feasible(6, graph))
        self.assertEqual(s.components(6, graph), (1, 2, 3))

    def test_canonical_partition_against_brute_force(self):
        # Check both directions of equality against all 120 relabelings.
        pairs = list(combinations(range(5), 2))
        brute_to_fast, fast_to_brute = {}, {}
        for bits in range(1024):
            edges = [e for i, e in enumerate(pairs) if bits & (1 << i)]
            brute = min(tuple(sorted(tuple(sorted((p[a], p[b]))) for a, b in edges))
                        for p in permutations(range(5)))
            fast = s.family(5, edges)
            self.assertEqual(brute_to_fast.setdefault(brute, fast), fast)
            self.assertEqual(fast_to_brute.setdefault(fast, brute), brute)
        self.assertEqual(len(brute_to_fast), 34)

    def test_bad_prompts(self):
        for text in ["03AB", "03AA?", "03ABBA?", "03AD?", "03A?", "xxAB?"]:
            with self.assertRaises(ValueError):
                s.parse(text)

    def test_same_degree_and_triangle_counts_different_labels(self):
        # A ten-cycle and two disjoint five-cycles.
        yes = [(i, (i+1) % 10) for i in range(10)]
        no = [(j+i, j+(i+1) % 5) for j in (0, 5) for i in range(5)]
        self.assertEqual(s.features(10, yes), s.features(10, no))
        self.assertNotEqual(s.family(10, yes), s.family(10, no))
        self.assertNotEqual(s.feasible(10, yes), s.feasible(10, no))


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = s.generate()

    def test_reference_benchmark(self):
        manifest = Path(__file__).resolve().parents[1] / "examples/scheduling-manifest.json"
        report = s.audit(self.data, 4)
        self.assertEqual(report, json.loads(manifest.read_text())["splits"])
        for summary in report.values():
            self.assertGreater(summary["one_edit_no_families"], 0)
            self.assertGreater(summary["disconnected"], 0)
            self.assertEqual(2 * summary["feature_lookup_correct"], summary["rows"])

        self.assertEqual(report["validation"]["cycle4_lookup_correct"], 216)
        self.assertEqual(report["validation"]["pairs"], 38)

    def test_wrong_pair(self):
        rows = [r.copy() for r in self.data["train"]]
        rows[0]["pair"] = "bogus"
        with self.assertRaisesRegex(ValueError, "pair"):
            s.audit(dict(self.data, train=rows), 4)

    def test_leakage_fails_even_after_relabeling(self):
        row = self.data["train"][0].copy()
        row["text"] = row["text"].translate(str.maketrans("AB", "BA"))
        corrupted = dict(self.data, validation=[row])
        with self.assertRaisesRegex(ValueError, "leaked"):
            s.audit(corrupted, 4)

    def test_bad_label(self):
        row = self.data["train"][0].copy()
        row["label"] ^= 1
        with self.assertRaisesRegex(ValueError, "Incorrect label"):
            s.audit(dict(self.data, train=[row]), 4)

    def test_views_do_not_change_split(self):
        single = s.generate(views=1)
        for split, rows in self.data.items():
            self.assertEqual({r["family"] for r in rows}, {r["family"] for r in single[split]})

    def test_tiny_fixture(self):
        path = Path(__file__).resolve().parents[1] / "examples/scheduling-pair.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual({r["label"] for r in rows}, {0, 1})
        self.assertEqual(len({s.features(*s.parse(r["text"])) for r in rows}), 1)
        for row in rows:
            self.assertIn(row, self.data["train"])


if __name__ == "__main__":
    unittest.main()
