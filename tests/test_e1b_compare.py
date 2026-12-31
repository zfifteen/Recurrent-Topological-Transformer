"""Regression cases for the E1b comparison script (docs/reproductions/e1b/compare.py)."""
import copy
import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e1b_compare", ROOT / "docs/reproductions/e1b/compare.py")
compare_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare_module)
REFERENCE = json.loads((ROOT / "examples/trained-routing.json").read_text())


def compare(change):
    linux = copy.deepcopy(REFERENCE)
    change(linux)
    return compare_module.compare(REFERENCE, linux)


class E1bCompareTest(unittest.TestCase):
    def test_reference_against_itself_is_exact(self):
        c = compare(lambda r: None)
        self.assertEqual(c["verdict"], "reproduced exactly")
        self.assertEqual(c["total_bits_compared"], 4 * 10 * 424)
        self.assertEqual(c["protocol"]["failures"], [])

    def test_missing_correctness_string_stops(self):
        c = compare(lambda r: r["scores"]["adaptive"]["correct_bits"].pop())
        self.assertEqual(c["verdict"], compare_module.STOP)
        self.assertIn("correctness_matrices", c["protocol"]["failures"])

    def test_short_correctness_string_stops(self):
        def change(r):
            r["scores"]["replay"]["correct_bits"][0] = r["scores"]["replay"]["correct_bits"][0][:-1]
        self.assertEqual(compare(change)["verdict"], compare_module.STOP)

    def test_non_binary_correctness_string_stops(self):
        def change(r):
            r["scores"]["frozen"]["correct_bits"][3] = "2" + r["scores"]["frozen"]["correct_bits"][3][1:]
        self.assertEqual(compare(change)["verdict"], compare_module.STOP)

    def test_changed_correctness_bit_is_a_discrepancy(self):
        def change(r):
            s = r["scores"]["adaptive"]["correct_bits"][0]
            r["scores"]["adaptive"]["correct_bits"][0] = ("1" if s[0] == "0" else "0") + s[1:]
        c = compare(change)
        self.assertEqual(c["total_bits_differing"], 1)
        self.assertNotEqual(c["verdict"], "reproduced exactly")

    def test_after_float_within_tolerance_is_exact_and_measured(self):
        def change(r):
            r["runs"][0]["after"]["adaptive"]["constraint_coverage"] += 1e-6
        c = compare(change)
        self.assertEqual(c["verdict"], "reproduced exactly")
        self.assertGreater(c["float_max_abs_diff"]["after"], 0)
        self.assertEqual(c["discrepancy_counts"]["float_after"], 1)
        self.assertEqual(c["discrepancies"][0]["path"], "runs[0].after.adaptive.constraint_coverage")
        self.assertTrue(c["discrepancies"][0]["within_tolerance"])

    def test_after_float_outside_tolerance_is_a_discrepancy(self):
        def change(r):
            r["runs"][0]["after"]["adaptive"]["constraint_coverage"] += 0.01
        c = compare(change)
        self.assertEqual(c["verdict"], "decision reproduced with discrepancies")
        self.assertFalse(c["discrepancies"][0]["within_tolerance"])

    def test_before_float_outside_tolerance_is_a_discrepancy(self):
        def change(r):
            r["runs"][4]["before"]["frozen"]["self_final"][2] += 1e-5
        c = compare(change)
        self.assertEqual(c["discrepancy_counts"]["float_before"], 1)
        self.assertEqual(c["verdict"], "decision reproduced with discrepancies")

    def test_discrete_diagnostics_must_match_exactly(self):
        for change in (lambda r: r["runs"][0]["after"]["adaptive"].__setitem__("correct", 213),
                       lambda r: r["runs"][0]["after"]["adaptive"]["odd_ids"].pop(),
                       lambda r: r["runs"][2].__setitem__("train_correct", 667)):
            c = compare(change)
            self.assertEqual(c["discrepancy_counts"]["discrete"], 1)
            self.assertNotEqual(c["verdict"], "reproduced exactly")

    def test_changed_seed_stops(self):
        c = compare(lambda r: r["runs"][0].__setitem__("seed", 99))
        self.assertEqual(c["verdict"], compare_module.STOP)
        self.assertIn("seeds_linux", c["protocol"]["failures"])

    def test_reordered_seeds_stop(self):
        c = compare(lambda r: r["runs"].reverse())
        self.assertEqual(c["verdict"], compare_module.STOP)

    def test_reversed_donors_stop(self):
        c = compare(lambda r: r["donors"].reverse())
        self.assertEqual(c["verdict"], compare_module.STOP)
        self.assertIn("donors_identical", c["protocol"]["failures"])

    def test_changed_energy_stops(self):
        c = compare(lambda r: r.__setitem__("energy", "measured"))
        self.assertEqual(c["verdict"], compare_module.STOP)

    def test_markdown_reports_stopped_comparison(self):
        linux = copy.deepcopy(REFERENCE)
        linux["donors"].reverse()
        text = compare_module.markdown(compare_module.compare(REFERENCE, linux), REFERENCE, linux)
        self.assertIn(compare_module.STOP, text)
        self.assertIn("donors_identical", text)


if __name__ == "__main__":
    unittest.main()
