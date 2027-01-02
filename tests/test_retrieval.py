from collections import Counter
from itertools import islice, product
import unittest

from retrieval import batches, DEVELOPMENT, GATE, LETTERS, path, TRAIN


def cycle_type(mapping):
    unseen = set(LETTERS)
    lengths = []
    while unseen:
        x = min(unseen)
        n = 0
        while x in unseen:
            unseen.remove(x)
            n += 1
            x = mapping[x]
        lengths.append(n)
    return tuple(sorted(lengths, reverse=True))


class RetrievalTests(unittest.TestCase):
    def test_stream_invariants(self):
        observed = set()
        for shapes in (TRAIN, DEVELOPMENT, GATE):
            types, orders, starts = set(), set(), set()
            for rows in islice(batches(19, shapes), 64):
                self.assertEqual(Counter((t[17], a) for t, a in rows),
                                 Counter({x: 2 for x in product("123", LETTERS)}))
                coverage = Counter()
                for t, answer in rows:
                    self.assertEqual(len(t.encode()), 19)
                    self.assertEqual(t[-1], "?")
                    self.assertNotIn(t, observed)
                    observed.add(t)
                    self.assertCountEqual(t[:16:2], LETTERS)
                    self.assertCountEqual(t[1:16:2], LETTERS)
                    mapping = dict(zip(t[:16:2], t[1:16:2]))
                    shape = cycle_type(mapping)
                    types.add(shape)
                    orders.add(t[:16:2])
                    starts.add(t[16])
                    coverage[shape, t[17], answer] += 1
                    walk = [t[16]]
                    for _ in range(int(t[17])):
                        # Look up the source in the raw pairs independently.
                        walk.append(t[2*t[:16:2].index(walk[-1])+1])
                    self.assertEqual(walk, path(t))
                    self.assertEqual(len(set(walk)), len(walk))
                    self.assertEqual(answer, walk[-1])
                    self.assertNotEqual(answer, walk[0])
                    self.assertEqual(answer == walk[1], t[17] == "1")
                if shapes != TRAIN:
                    self.assertEqual(coverage, Counter(product(shapes, "123", LETTERS)))
            self.assertEqual(types, set(shapes))
            self.assertGreater(len(orders), 2000)
            self.assertEqual(starts, set(LETTERS))
        self.assertEqual(len(set(TRAIN + DEVELOPMENT + GATE)), 9)

    def test_seed_pairing_and_renaming(self):
        a, b = batches(77, TRAIN), batches(77, TRAIN)
        for _ in range(3):
            self.assertEqual(next(a), next(b))
        rename = dict(zip(LETTERS, reversed(LETTERS)))
        for text, _ in next(batches(91, GATE)):
            mapping = dict(zip(text[:16:2], text[1:16:2]))
            renamed = {rename[x]: rename[y] for x, y in reversed(list(mapping.items()))}
            self.assertEqual(cycle_type(mapping), cycle_type(renamed))
            self.assertNotIn(cycle_type(renamed), TRAIN + DEVELOPMENT)


class ModelTests(unittest.TestCase):
    def test_reference_and_causality(self):
        from importlib.util import find_spec
        if not find_spec("torch"):
            self.skipTest("Requires torch")
        import torch
        from rtt_train.retrieve import model_for, verify
        for width in (32, 64):
            model = model_for(101, width)
            t = next(batches(23, TRAIN))[0][0]
            verify(model, [t, t[:12]])
            self.assertIsNone(model.meeting_bias)
            self.assertEqual((model.cfg.steps, model.cfg.k, model.cfg.gain), (4, 0, 0))
            with torch.no_grad():
                _, trace = model([t, t[:12] + "AAAAA1?"])
            self.assertEqual(len(trace), 4)
            for step in trace:
                torch.testing.assert_close(step["states"][0,:12], step["states"][1,:12], rtol=0, atol=0)
                self.assertFalse(step["support"].triu().any())

    def test_choose_development_only(self):
        from importlib.util import find_spec
        if not find_spec("torch"):
            self.skipTest("Requires torch")
        from rtt_train.retrieve import choose
        results = {"runs": [
            dict(seed=seed, width=32, rate=.003,
                 hits={"1000": [0, 22, 30], "2000": [40, 20, 30]})
            for seed in (101, 102)
        ]}
        results["runs"].append(dict(seed=101, width=64, rate=.001, hits={"1000": [99, 99, 99]}))
        self.assertEqual(choose(results), (1000, 32, .003))

    def test_shortcuts(self):
        from importlib.util import find_spec
        if not find_spec("torch"):
            self.skipTest("Requires torch")
        from rtt_train.retrieve import evaluation, shortcuts
        for shapes in (DEVELOPMENT, GATE):
            self.assertEqual(shortcuts(evaluation(shapes)), [[1024,0,1024],[1024,0,0],[1024,0,0]])

    def test_frozen_recipe_and_gate_record(self):
        from importlib.util import find_spec
        if not find_spec("torch"):
            self.skipTest("Requires torch")
        import json
        from pathlib import Path
        from rtt_train.retrieve import choose, FROZEN

        dev = json.loads(Path("examples/retrieval-development.json").read_text())
        gate = json.loads(Path("examples/retrieval-gate.json").read_text())
        self.assertEqual(choose(dev), FROZEN)
        self.assertEqual([r["seed"] for r in gate["runs"]], list(range(201, 211)))
        passed = 0
        for r in gate["runs"]:
            self.assertEqual((r["steps"], r["width"], r["rate"]), FROZEN)
            self.assertEqual(r["completed"], r["steps"])
            hits = r["hits"][str(r["steps"])]
            self.assertEqual(len(hits), 3)
            self.assertTrue(all(0 <= n <= 1024 for n in hits))
            passed += 10 * hits[2] >= 9 * 1024
        self.assertEqual(passed, 0)
