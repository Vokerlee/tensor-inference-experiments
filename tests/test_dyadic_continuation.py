"""Domain, tie, recoding and evidence-corruption checks for the fixed menu."""

import copy
from hashlib import sha256
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_dyadic_continuation import verify_controls, verify_row, verify_table
from dyadic_continuation import Carrier, critical_level, encode, nearest, query, recode
from probe_dyadic_continuation import ROW, controls, row_record


class DyadicContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.controls = controls()

    def test_exact_ties_and_negative_rounding(self):
        for numerator, expected in ((2, 0), (6, 2), (-2, 0), (-6, -2), (5, 1)):
            self.assertEqual(nearest(numerator, 4), expected)

    def test_same_nearest_code_needs_the_extra_information(self):
        first, second = encode(3, 4), encode(5, 4)
        self.assertEqual(first.code, second.code)
        self.assertEqual([query(first, 1), query(second, 1)], [0, 1])
        self.assertEqual([nearest(first.code, 2), nearest(second.code, 2)], [0, 0])

    def test_negative_queries_preserve_sign_symmetry(self):
        for numerator, denominator in ((1, 2), (3, 2), (4, 1), (17, 4), (127, 1)):
            positive, negative = encode(numerator, denominator), encode(-numerator, denominator)
            for h in range(9):
                self.assertEqual(query(negative, h), -query(positive, h))

    def test_independent_replay_of_tiny_ties_and_extreme_codes(self):
        for source in ((0, 0, 0), (1, -255, -1), (1, -255, 1),
                       (3, -1, -1), (3, -1, 1), (127, 0, -1), (127, 0, 1)):
            verify_row(row_record(*source))

    def test_unclipped_updates_preserve_later_answers(self):
        state = encode(17, 4)
        for h in range(9):
            changed = recode(state, h)
            for further in range(9 - h):
                self.assertEqual(query(changed, further), query(state, h + further))

    def test_domain_and_initial_clipping_are_rejected(self):
        for code, bit in ((128, 0), (0, 1), (1, 2), (True, 0)):
            with self.assertRaises(ValueError):
                Carrier(code, bit)
        for numerator, denominator in ((128, 1), (509, 4), (0, 0), (0, -1), (True, 1)):
            with self.assertRaises(ValueError):
                encode(numerator, denominator)
        with self.assertRaises(ValueError):
            critical_level(0)
        for level, limit in ((-1, 7), (True, 7), (1, 0), (1, True)):
            with self.assertRaises(ValueError):
                query(Carrier(1, 0), level, limit)

    def test_large_coarsening_has_a_bounded_zero_shortcut(self):
        self.assertEqual(query(Carrier(127, 1), 10000000), 0)
        self.assertEqual(recode(Carrier(-127, 0), 10000000), Carrier(0, 0))

    def test_complete_lower_certificate_and_negative_controls(self):
        result = verify_controls(self.controls)
        self.assertEqual(result["certificate_classes"], 257)
        self.assertEqual(result["mixing_controls"], 4)

    def test_corrupted_source_code_bit_query_or_update_is_rejected(self):
        record = list(row_record(17, -2, 1))
        for field in (0, 3, 4, 6, 15, 24):
            changed = record.copy()
            changed[field] += 1
            with self.assertRaises(ValueError):
                verify_row(tuple(changed))

    def test_corrupted_certificate_or_negative_control_is_rejected(self):
        for family, field in (("certificate", "bf16_word"),
                              ("double_rounding", "direct"),
                              ("arbitrary_scale", "step380over127"),
                              ("clipped_overwrite", "step8"),
                              ("mixing", "sum_then_step2")):
            changed = copy.deepcopy(self.controls)
            changed[family][0][field] += 1
            with self.assertRaises(ValueError):
                verify_controls(changed)

    def test_truncated_or_reordered_table_is_rejected(self):
        for data in (b"x", ROW.pack(*row_record(1, -2, 1))):
            metadata = dict(struct=ROW.format, row_bytes=ROW.size, bytes=len(data),
                            sha256=sha256(data).hexdigest(), summary={})
            with self.assertRaises(ValueError):
                verify_table(metadata, data)


if __name__ == "__main__":
    unittest.main()
