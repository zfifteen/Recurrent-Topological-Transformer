import unittest

import numpy as np

from probe import paired_summary, permutation_band, readout
from power import balanced_draws, shift_rates
from rtt import Config, run


class ProbeTests(unittest.TestCase):
    def test_frozen_selection(self):
        cfg = Config(steps=1)
        a, _ = run("abcdefghi", cfg)
        b, _ = run("abcdefghi", cfg, freeze_routes=True)
        np.testing.assert_array_equal(a, b)
        c, trace = run("abcdefghi", freeze_routes=True)
        self.assertTrue(all(t["changed_edges"] == 0 for t in trace[1:]))
        self.assertFalse(np.allclose(b, c))
        self.assertFalse(np.allclose(c, run("abcdefghi")[0]))

    def test_prefix(self):
        x, _ = run("abcdefghi", freeze_routes=True)
        y, _ = run("abcdefghiXYZ", freeze_routes=True)
        np.testing.assert_allclose(x, y[:len(x)], atol=1e-12)

    def test_family_weighting(self):
        rows = [{"family": key} for key in ["a", "a", "b"]]
        summary = paired_summary([[1, 1, -1], [1, 1, -1]], rows)
        self.assertEqual(summary["mean_pp"], 0)
        self.assertEqual(summary["seed_ci95_pp"], [0, 0])
        self.assertEqual(summary["family_ci95_pp"], [-100, 100])

    def test_joint_draws_reweight_duplicates_and_missing_groups(self):
        # The first two pairs share half the weight. The last has half to itself.
        delta = np.array([[0, 30, 90], [60, 30, -30]])
        groups = np.array([0, 0, 1])
        seeds = np.array([[0], [1]])
        pairs = np.array([[0, 1, 2]])
        scores, missing = balanced_draws(delta, groups, seeds, pairs)
        np.testing.assert_allclose(scores, [52.5, 7.5])
        np.testing.assert_array_equal(missing, [0])
        # In the second draw the singleton group disappears and pair one repeats.
        pairs = np.array([[0, 1, 2], [1, 1, 0], [2, 2, 2]])
        scores, missing = balanced_draws(delta, groups, np.array([[0, 0], [0, 0], [0, 1]]), pairs)
        np.testing.assert_allclose(scores, [52.5, 20, 30])
        np.testing.assert_array_equal(missing, [0, 1, 1])

    def test_permutation_endpoint_rounds_after_exact_interpolation(self):
        # The lower quantile lies 3/8 of the way from 531 to 533 hits out of 1200.
        hits = np.zeros((256, 1, 1200), dtype=bool)
        hits[:7, :, :531] = True
        hits[7:, :, :533] = True
        self.assertEqual(permutation_band(hits, [slice(None)]), [44.312, 44.417])
        self.assertIsNone(permutation_band(hits, []))

    def test_power_requires_detection_and_a_five_point_estimate(self):
        # At a five-point shift, estimates are 3, 4, 5, 6 and 7.
        noise = np.arange(-2, 3)
        rates = shift_rates(noise, 3)
        self.assertEqual(rates["power"], 0.8)
        self.assertEqual(rates["rule_pass_at_target"], 0.6)
        self.assertEqual(rates["mde80_pp"], 4.1)
        self.assertEqual(rates["rule_mde80_pp"], 6)
        # An estimate exactly at the cutoff fails, even above five.
        self.assertEqual(shift_rates(noise, 6)["rule_pass_at_target"], 0.2)

    def test_readout_handles_constant_columns_and_unseen_extremes(self):
        x = np.array([[0, 0], [1, 0], [2, 0], [3, 0]])
        y = np.array([0, 0, 1, 1])
        z = np.array([[0, 0], [3, 0], [-10000, 9]])
        np.testing.assert_array_equal(readout(x, y, z), [0, 1, 0])


if __name__ == "__main__":
    unittest.main()
