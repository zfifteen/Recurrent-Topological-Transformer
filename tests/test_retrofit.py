import unittest

import numpy as np

from retrofit import LoopPlan, PLANS


class RetrofitTests(unittest.TestCase):
    def test_one_loop_exactly_replays_stack(self):
        rng = np.random.default_rng(17)
        for plan in PLANS.values():
            layers = rng.normal(size=(plan.depth, 4, 4))
            x = rng.normal(size=(3, 4))
            expected = x
            for layer in layers:
                expected = np.tanh(expected @ layer)
            got = plan.forward(layers, x, apply=lambda layer, h, i, t: np.tanh(h @ layer),
                               bridge=lambda *_: self.fail("bridge on first pass"))
            np.testing.assert_array_equal(got, expected)

    def test_only_middle_repeats_with_same_objects(self):
        layers = [object() for _ in range(4)]
        calls = []

        def apply(layer, x, i, step):
            self.assertIs(layer, layers[i])
            calls.append((i, step))
            return x + str(i)

        def bridge(prelude, x, step):
            self.assertEqual(prelude, "0")
            self.assertEqual(step, 2)
            return x + "/"

        out = LoopPlan(4, 1, 3).forward(layers, "", loops=2, apply=apply, bridge=bridge)
        self.assertEqual(out, "012/123")
        self.assertEqual(calls, [(0, 0), (1, 1), (2, 1), (1, 2), (2, 2), (3, 0)])

    def test_invalid_plans_and_depths(self):
        with self.assertRaises(ValueError):
            LoopPlan(5, 1, 6)
        plan = LoopPlan(3, 1, 2)
        for layers, loops in [([0]*3, 1.5), ([], 1), ([0]*3, 0), ([0]*3, 2), ([0]*3, 9)]:
            with self.assertRaises(ValueError):
                plan.forward(layers, None, apply=None, loops=loops)
