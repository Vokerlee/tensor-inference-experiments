"""Controls for source budgets, dyadic banks and independent upward queries."""

import copy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_norm_bank_fairness import (bank_reference, ceil_ratio_level, comparison_reference,
                                      identity, reference_methods)
from norm_bank_fairness import comparisons, evaluate_bank, prepare_bank, upward_products
from norm_summary_native import INF, TWO, envelope, family, multiply, ratio_word


class NormBankFairnessTests(unittest.TestCase):
    def test_exact_power_and_adjacent_shape_cells(self):
        cases = ((1, 1, 0), (2, 1, 1), (3, 1, 2), (4, 1, 2),
                 (5, 1, 3), (1, 2, -1), (3, 4, 0), (1, 4, -2))
        for numerator, denominator, expected in cases:
            self.assertEqual(ceil_ratio_level(numerator, denominator), expected)

    def test_fixed_families_use_existing_three_norm_group_semantics(self):
        for name in ("small-old", "small-new", "overflow"):
            case = family(name)
            profiles = case["profiles"]
            bank = prepare_bank(profiles)
            self.assertEqual(bank, bank_reference(profiles))
            coefficients = np.array([case["base"]["coefficients"]], dtype=np.uint32)
            actual = evaluate_bank(coefficients, profiles, bank)
            expected = reference_methods(coefficients, profiles, bank_reference(profiles))
            for key in actual:
                np.testing.assert_array_equal(actual[key], expected[key])
            existing = envelope(coefficients[0].tolist(), profiles)
            self.assertEqual(int(actual["T3"][0]), existing["T"])
            self.assertEqual(int(actual["G3"][0]), existing["grouped"])
            self.assertLessEqual(int(actual["T2"][0]), int(actual["G2"][0]))
            self.assertLessEqual(int(actual["G2"][0]), int(actual["R2"][0]))

    def test_two_source_budget_does_not_read_C(self):
        profiles = [[ratio_word(64), ratio_word(1), ratio_word(8)],
                    [ratio_word(8), ratio_word(8), ratio_word(8)]]
        coefficients = np.array([[ratio_word(1), ratio_word(8), ratio_word(1)],
                                 [ratio_word(1), ratio_word(8), ratio_word(100)]], dtype=np.uint32)
        results = evaluate_bank(coefficients, profiles, prepare_bank(profiles))
        for name in ("R2", "T2", "G2"):
            self.assertEqual(results[name][0], results[name][1])

    def test_empty_groups_and_zero_source_are_safe(self):
        profiles = [[0, 0, 0], [0, 0, 0]]
        bank = prepare_bank(profiles)
        self.assertEqual(bank["groups2"], [])
        self.assertEqual(bank["groups3"], [])
        coefficients = np.array([[ratio_word(1)] * 3, [0] * 3], dtype=np.uint32)
        for values in evaluate_bank(coefficients, profiles, bank).values():
            np.testing.assert_array_equal(values, [0, 0])
        bank = prepare_bank([[ratio_word(2)] * 3])
        for values in evaluate_bank(np.zeros((1, 3), dtype=np.uint32), [[ratio_word(2)] * 3], bank).values():
            np.testing.assert_array_equal(values, [0])

    def test_zero_receivers_are_not_assigned_group_cells(self):
        columns = [[0, 0, 0], [ratio_word(4), ratio_word(1), ratio_word(2)]]
        bank = prepare_bank(columns)
        self.assertEqual(bank["groups2"][0]["members"], [1])
        self.assertEqual(bank["scalar_fields"]["G2"], 2)
        self.assertEqual(bank["scalar_fields"]["G3"], 3)

    def test_partial_zero_nonfinite_and_noninteger_profiles_are_rejected(self):
        for profiles in ([[1, 0, 1]], [[INF] * 3], [[-1] * 3], [[True] * 3], [[0.5] * 3], []):
            with self.assertRaises(ValueError):
                prepare_bank(profiles)

    def test_outward_product_boundaries(self):
        left = np.array([1, 1, 0x7F7FFFFF, 0], dtype=np.uint32)
        right = np.array([1, TWO, TWO, 0x7F7FFFFF], dtype=np.uint32)
        expected = np.array([multiply(int(a), int(b)) for a, b in zip(left, right)], dtype=np.uint32)
        np.testing.assert_array_equal(upward_products(left, right), expected)
        np.testing.assert_array_equal(expected, [1, 2, INF, 0])

    def test_overflow_is_retained_and_headroom_is_not_invented(self):
        case = family("overflow")
        norms = case["profiles"]
        methods = evaluate_bank(np.array([case["base"]["coefficients"]], dtype=np.uint32), norms, prepare_bank(norms))
        methods["prefix"] = methods["G2"].copy()
        summary = comparisons(methods)
        self.assertEqual(summary, comparison_reference(methods))
        self.assertEqual(summary["infinite_counts"]["G3"], 1)
        self.assertEqual(summary["doubled_full_bounds"]["T3"]["vacuous"], 1)
        self.assertEqual(summary["doubled_full_bounds"]["T3"]["finite_headroom"], 0)

    def test_all_exceptional_ratio_cases_have_explicit_counts(self):
        words = np.array([0, ratio_word(1), INF], dtype=np.uint32)
        methods = {name: words.copy() for name in ("R2", "T2", "G2", "T3", "G3", "prefix")}
        summary = comparisons(methods)
        self.assertEqual(summary, comparison_reference(methods))
        for pair in summary["pairwise"]:
            self.assertEqual((pair["below"], pair["equal"], pair["above"]), (0, 3, 0))
            self.assertEqual(pair["ratio"]["finite_positive_denominator_cases"], 1)
            self.assertEqual(pair["ratio"]["denominator_zero"], 1)
            self.assertEqual(pair["ratio"]["denominator_infinite"], 1)

    def test_membership_and_single_word_corruption_change_evidence(self):
        profiles = [[ratio_word(4), ratio_word(1), ratio_word(2)]]
        original = prepare_bank(profiles)
        broken = copy.deepcopy(original)
        broken["groups2"][0]["maxima"][0] ^= 1
        self.assertNotEqual(broken, bank_reference(profiles))
        words = np.array([ratio_word(1), ratio_word(2)], dtype=np.uint32)
        before = identity(words)
        words[1] ^= 1
        self.assertNotEqual(identity(words), before)


if __name__ == "__main__":
    unittest.main()
