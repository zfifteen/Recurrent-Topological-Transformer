import unittest
from itertools import combinations

import numpy as np

from matched import supports
from rtt import Config, rank_mod2, route, run, topology, triangle_messages


class HomologyTests(unittest.TestCase):
    def test_binary_dependency(self):
        self.assertEqual(rank_mod2([3, 5, 6, 0]), 2)

    def test_isolated_vertices(self):
        self.assertEqual(topology(np.zeros((4, 4)))["beta0"], 4)

    def test_square_then_diagonal(self):
        a = np.zeros((4, 4), bool)
        a[1, 0] = a[2, 1] = a[3, 2] = a[3, 0] = True
        self.assertEqual(topology(a)["beta1"], 1)
        a[2, 0] = True
        self.assertEqual(topology(a)["beta1"], 0)

    def test_complete_complex(self):
        for n in range(1, 10):
            t = topology(np.tri(n, k=-1))
            self.assertEqual((t["beta0"], t["beta1"]), (1, 0))
            self.assertEqual(t["triangles"], len(list(combinations(range(n), 3))))

    def test_matched_pair(self):
        a, b = supports()
        for axis in [0, 1]:
            np.testing.assert_array_equal(a.sum(axis), b.sum(axis))
        for mask, loops in [(a, 2), (b, 1)]:
            self.assertEqual(topology(mask), dict(vertices=7, edges=15,
                                                  triangles=10, beta0=1, beta1=loops))

    def test_rejects_noncausal(self):
        for mask in (np.eye(3), np.ones((2, 3)), np.triu(np.ones((3, 3)), 1)):
            with self.assertRaises(ValueError):
                topology(mask)


class ModelTests(unittest.TestCase):
    def test_support_and_weights(self):
        mask, w = route(np.zeros((5, 5)), 2)
        np.testing.assert_array_equal(mask.sum(1), [0, 1, 2, 2, 2])
        np.testing.assert_array_equal(np.flatnonzero(mask[4]), [0, 1])
        self.assertFalse(np.triu(w, 1).any())
        np.testing.assert_allclose(w.sum(1), 1)

    def test_triangle_gate(self):
        mask, w = route(np.zeros((3, 3)), 0)
        v = np.array([[3.], [6.], [10.]])
        np.testing.assert_allclose(triangle_messages(mask, w, v)[:, 0], [0, 0, 2])
        mask[1, 0] = False
        self.assertFalse(triangle_messages(mask, w, v).any())

    def test_causal_prefix(self):
        x, _ = run("abcde")
        y, _ = run("abcde123")
        np.testing.assert_allclose(x, y[:5], atol=1e-12)

    def test_deterministic(self):
        first, a = run("sample")
        second, b = run("sample")
        np.testing.assert_array_equal(first, second)
        self.assertEqual(a, b)

    def test_gain_changes_states_after_shared_first_selection(self):
        a, ta = run("abcde", Config(steps=1))
        b, tb = run("abcde", Config(steps=1, gain=0))
        self.assertEqual(ta, tb)
        self.assertFalse(np.allclose(a, b))

    def test_routing_invariants(self):
        for seed in range(5):
            for k in (0, 1, 2):
                _, trace = run("six bytes", Config(seed=seed, k=k))
                for t in trace:
                    self.assertEqual(t["beta0"], 1)
                    if k == 2:
                        self.assertEqual(t["beta1"] + t["triangles"],
                                         t["edges"] - t["vertices"] + 1)
                    else:
                        self.assertEqual(t["beta1"], 0)

    def test_single_byte(self):
        x, trace = run("x")
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(trace[-1]["edges"], 0)

    def test_byte_limit(self):
        self.assertEqual(run("é")[0].shape[0], 2)
        for text in ("", "a" * 65):
            with self.assertRaises(ValueError):
                run(text)

    def test_invalid_config(self):
        for kw in [dict(seed=-1), dict(steps=0), dict(k=-1), dict(gain=np.inf)]:
            with self.assertRaises(ValueError):
                Config(**kw)


if __name__ == "__main__":
    unittest.main()
