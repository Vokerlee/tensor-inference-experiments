"""Adversarial controls for summary domains and independent continuation evidence."""

from copy import deepcopy
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_continuation_summary import audit_family_group, audit_grid, round_significand
from probe_continuation_summary import ALPHABET, family_records, fixed_grid_records
from rounded_block_summary import concatenate, identity, leaf, prepare


class ContinuationSummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = fixed_grid_records()
        cls.small_family = family_records()[0]

    def test_complete_native_grid_domain(self):
        result = audit_grid(self.grid)
        self.assertEqual(result["queries"], 2340)
        self.assertGreater(result["accepted"], 0)
        self.assertGreater(result["rejected"], 0)

    def test_all_ordered_splits_and_three_leaf_associations(self):
        for tape in product(ALPHABET, repeat=3):
            values = [leaf(term, 5) for term in tape]
            self.assertEqual(concatenate(concatenate(values[0], values[1]), values[2]),
                             concatenate(values[0], concatenate(values[1], values[2])))
            expected = prepare(tape, 5)
            for split in range(4):
                self.assertEqual(expected, concatenate(prepare(tape[:split], 5),
                                                       prepare(tape[split:], 5)))
            self.assertEqual(expected, concatenate(identity(5), expected))
            self.assertEqual(expected, concatenate(expected, identity(5)))

    def test_corrupted_displacement_is_rejected(self):
        broken = deepcopy(self.grid)
        broken["records"][0]["summary"][0][0] += 1
        with self.assertRaisesRegex(ValueError, "summary"):
            audit_grid(broken)

    def test_enlarged_or_shrunk_domain_is_rejected(self):
        for delta in (-2, 2):
            broken = deepcopy(self.grid)
            broken["records"][0]["summary"][0][1] += delta
            with self.assertRaisesRegex(ValueError, "summary"):
                audit_grid(broken)

    def test_wrong_parity_domain_is_rejected(self):
        broken = deepcopy(self.grid)
        broken["records"][0]["summary"].reverse()
        with self.assertRaisesRegex(ValueError, "summary"):
            audit_grid(broken)

    def test_complete_two_binade_family(self):
        result = audit_family_group(self.small_family)
        self.assertEqual(result["tapes"], 2)
        self.assertEqual(result["signatures"], 2)
        self.assertEqual(result["queries"], 4)

    def test_equal_histogram_does_not_authorize_wrong_source_order(self):
        broken = deepcopy(self.small_family)
        broken["records"][0]["tape"][:2] = list(reversed(broken["records"][0]["tape"][:2]))
        with self.assertRaisesRegex(ValueError, "source order"):
            audit_family_group(broken)

    def test_saved_native_result_corruption_is_rejected(self):
        broken = deepcopy(self.small_family)
        broken["records"][0]["outputs"][0] += 1
        with self.assertRaisesRegex(ValueError, "outputs"):
            audit_family_group(broken)

    def test_missing_order_word_is_rejected(self):
        broken = deepcopy(self.small_family)
        broken["records"].pop()
        with self.assertRaisesRegex(ValueError, "exhaustively"):
            audit_family_group(broken)

    def test_late_context_and_grid_restrictions(self):
        summary = prepare((Fraction(1, 2),), 5)
        self.assertNotEqual(summary.apply(17) - 17, summary.apply(18) - 18)
        with self.assertRaises(ValueError):
            summary.apply(16)
        with self.assertRaises(TypeError):
            summary.apply(17.0)
        with self.assertRaises(ValueError):
            concatenate(summary, identity(6))
        with self.assertRaises(ValueError):
            identity(1)

    def test_independent_rounding_handles_binade_and_negative_ties(self):
        self.assertEqual(round_significand(Fraction(65, 2), 5), 32)
        self.assertEqual(round_significand(Fraction(67, 2), 5), 34)
        self.assertEqual(round_significand(Fraction(-67, 2), 5), -34)


if __name__ == "__main__":
    unittest.main()
