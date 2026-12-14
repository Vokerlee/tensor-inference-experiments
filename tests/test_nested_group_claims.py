"""Finite arithmetic and claim contracts for the frozen grouped-producer family."""

from fractions import Fraction
import json
import unittest

from audit_nested_group_claims import corruptions_rejected, validate
from nested_group_claims import (
    CENTER, CENTER_WORD, DELTA, ETA, accounting, bf16, execute, fixture, readout, round_word,
)
from probe_nested_group_claims import collect


class NestedGroupContracts(unittest.TestCase):
    def test_source_domain_and_geometry(self):
        for word, exact in [(0x3F80, 1), (0x3400, DELTA), (0x3380, ETA), (0xB380, -ETA)]:
            self.assertEqual(bf16(word), exact)
        for bad in [0, 8, True, 2.0]:
            with self.assertRaises(ValueError):
                fixture(bad)
        for bad in [1, 0x8000, 0x7F80, 0x7FC0]:
            with self.assertRaises(ValueError):
                bf16(bad)
        source = fixture(2)
        for bad in [-1, 3, True]:
            with self.assertRaises(ValueError):
                execute(source, bad)
        source["initial"][0] = CENTER_WORD
        with self.assertRaises(ValueError):
            execute(source, 0)

    def test_nearest_even_and_exact_conversion_domain(self):
        self.assertEqual(round_word(1 + ETA), 0x3F800000)
        self.assertEqual(round_word(CENTER + ETA), 0x3F800002)
        self.assertEqual(round_word(CENTER + DELTA - ETA), 0x3F800002)
        self.assertEqual(round_word(-(CENTER + ETA)), 0xBF800002)
        for bad in [Fraction(1, 3), 1 + Fraction(1, 1 << 25), Fraction(1, 1 << 127)]:
            with self.assertRaises(ValueError):
                round_word(bad)

    def test_one_fixed_source_across_models_and_claims(self):
        source = fixture(2)
        before = json.dumps(source, sort_keys=True)
        self.assertEqual(source["rhs_columns"][0], [0x3F80, 0x3400, 0, 0, 0x3380, 0xB380, 0, 0])
        self.assertEqual(source["rhs_columns"][1], [0x3F80, 0x3400, 0, 0, 0x3380, 0, 0xB380, 0])
        for model in range(3):
            row = execute(source, model)
            for mask in range(8):
                readout(row, [1 if mask & (1 << j) else -1 for j in range(3)])
        self.assertEqual(json.dumps(source, sort_keys=True), before)

    def test_complete_step_basis_and_zero_padding(self):
        for level in range(1, 8):
            source = fixture(level)
            for model in range(level + 1):
                result = execute(source, model)
                expected = [0x3F800001 + int(model < r) for r in range(1, level + 1)]
                self.assertEqual(result["outputs"], expected + [0] * (128 - level))

    def test_all_binary_guard_words(self):
        for level in (1, 2, 3):
            source = fixture(level)
            models = [execute(source, j) for j in range(level + 1)]
            for mask in range(1 << (level + 1)):
                signs = [1 if mask & (1 << j) else -1 for j in range(level + 1)]
                for j, row in enumerate(models):
                    result = readout(row, signs)
                    self.assertEqual(result["word"], 0x34000000 if signs[j] > 0 else 0xB4000000)
                    self.assertEqual(result["positive"], signs[j] > 0)

    def test_equal_endpoints_do_not_certify_the_interior(self):
        source = fixture(2)
        signs = [-1, 1, -1]
        results = [readout(execute(source, j), signs)["positive"] for j in range(3)]
        self.assertEqual(results, [False, True, False])
        control = accounting(2, signs)
        self.assertTrue(control["endpoint_agreement"])
        self.assertTrue(control["endpoint_interior_conflict"])
        self.assertIsNone(control["robust_label"])

    def test_batched_identification_and_conditional_probe_bound(self):
        for level in (1, 7):
            source = fixture(level)
            signatures = {tuple(execute(source, j)["outputs"]) for j in range(level + 1)}
            self.assertEqual(len(signatures), level + 1)
            for signs in [[-1] * (level + 1), [1] * (level + 1), [1] + [-1] * level]:
                cost = accounting(level, signs)
                self.assertEqual(cost["claim_calls"], int(len(set(signs)) != 1))
                self.assertEqual(cost["identification_calls"], 1)
                self.assertEqual(cost["k_panels_per_probe"], 2 if level == 7 else 1)
                self.assertEqual(cost["final_output_bytes"], 512)
                self.assertIsNone(cost["exported_partial_count"])
                self.assertIsNone(cost["native_cycles"])

    def test_independent_replay_and_six_corruptions(self):
        data = collect((1, 2))
        counts, _ = validate(*data, levels=(1, 2))
        self.assertEqual(counts["claim_words"], 12)
        self.assertEqual(corruptions_rejected(*data, levels=(1, 2)),
                         ["source", "partial", "accumulator", "missing_group", "guard", "zero_call"])


if __name__ == "__main__":
    unittest.main()
