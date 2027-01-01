from importlib.util import find_spec
import unittest

if find_spec("torch") is None:
    raise unittest.SkipTest("Install torch==2.10.0 for the trainable block")

from rtt_train.crossed import COLUMNS
from rtt_train.crossed_summary import grid, interval


class CrossedTests(unittest.TestCase):
    def test_complete_paired_contrasts(self):
        data = grid()
        self.assertEqual(len(data), 420)
        expected = {"first": (0.03472, -10.86213, 10.93157), "second": (-3.32031, -11.95428, 5.31366)}
        for b, cols in COLUMNS.items():
            d = []
            for seed in range(37, 57):
                hits = [int(data[b, seed, c]["hits600"]) for c in cols]
                d.append((hits[0] - sum(hits[1:]) / (len(cols) - 1)) * 100 / 64)
            self.assertEqual(interval(d), expected[b])

    def test_interval_uses_twenty_seeds(self):
        self.assertEqual(interval([1, -1] * 10), (0, -0.48017, 0.48017))


class StructureTests(unittest.TestCase):
    def test_cycle_and_distance_counts(self):
        from rtt_train.shuffle_structure import counts

        # A square with a diagonal and an isolated vertex.
        cycles, distances = counts(5, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])
        self.assertEqual((cycles[3], cycles[4], cycles.sum()), (2, 1, 3))
        self.assertEqual((distances[1], distances[2], distances.sum()), (5, 1, 6))

    def test_same_graph_descriptions(self):
        from rtt_train.shuffle_views import views
        from scheduling import family, parse

        texts = views("04ABBCDA?")
        self.assertEqual(texts, ("04ABBCDA?", "04DCCBAD?", "04DABCAB?", "04BACBAD?"))
        self.assertEqual(len({family(*parse(t)) for t in texts}), 1)

    def test_initial_head_separation(self):
        import torch
        from rtt_train.shuffle_structure import separation

        x = torch.arange(128, dtype=torch.float64).reshape(64, 2) / 128
        y = torch.arange(64) % 2
        head = torch.zeros((2, 2), dtype=x.dtype, requires_grad=True)
        torch.nn.functional.cross_entropy(x @ head, y).backward()
        score = separation(x.numpy(), y[:, None].numpy())[0]
        self.assertAlmostEqual(score, 8 * head.grad.square().sum().item())

    def test_views_match_original_records(self):
        import csv
        from pathlib import Path

        with Path("examples/shuffle-views.tsv").open() as source:
            rows = list(csv.DictReader(source, delimiter="\t"))
        data = grid()
        keys = [(r["batch"], int(r["seed"]), int(r["column"])) for r in rows]
        self.assertEqual(keys, list(data))
        for k, row in zip(keys, rows):
            self.assertEqual(row["original"], data[k]["hits600"])
            self.assertEqual(row["rename"], row["original"])
            self.assertTrue(all(0 <= int(row[f]) <= 64 for f in ("order", "endpoints")))
