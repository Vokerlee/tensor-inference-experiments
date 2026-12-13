"""Semantic controls for query preservation, domain limits and information loss."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from dyadic_error_profiles import (
    ErrorProfile, covering_exponent, merge, residual_word, singleton, summarize,
)


class ErrorProfileTests(unittest.TestCase):
    def test_signed_zeros_are_a_merge_identity(self):
        zero = summarize([0, 0x8000])
        value = singleton(0xBF90)
        self.assertEqual(merge(zero, value), value)
        self.assertEqual(zero.response(-1000), 0)

    def test_subnormal_errors_are_not_flushed(self):
        self.assertEqual(residual_word(0x0081, -132), 1)
        self.assertEqual(residual_word(0x8081, -132), 1)

    def test_bf16_reconstruction_overflow_does_not_destroy_error_bits(self):
        self.assertEqual(residual_word(0x7F7F, 128), (120 + 127) << 7)
        self.assertEqual(residual_word(0x7F7F, 129), 0x7F7F)

    def test_domain_and_finer_queries_are_explicit(self):
        for source in (1, 0x7F80, 0x7FC0, True, -1, 65536):
            with self.assertRaises(ValueError):
                singleton(source)
        profile = singleton(0x4280)
        with self.assertRaises(ValueError):
            profile.response(profile.lower - 1)
        with self.assertRaises(ValueError):
            merge(profile, singleton(0x4280, 7))
        with self.assertRaises(ValueError):
            ErrorProfile(127, 0x4280, ())

    def test_unknown_final_maximum_and_merge_order(self):
        sources = [0x0081, 0xBF80, 0x3F90, 0x4280, 0x7F7F, 0x8000]
        left = summarize(sources)
        right = summarize(reversed(sources))
        balanced = merge(summarize(sources[:3]), summarize(sources[3:]))
        self.assertEqual(left, right)
        self.assertEqual(left, balanced)
        self.assertLessEqual(len(left.errors), 8)
        self.assertLessEqual(len(summarize(sources, 7).errors), 4)

    def test_late_tolerance_distinguishes_fixed_budget_collision(self):
        first = summarize([0x40E0, 0x3E00], 7)
        second = summarize([0x40E0, 0x3E40], 7)
        for profile in (first, second):
            safe = max(a for a in range(profile.lower, profile.upper)
                       if profile.response(a) <= 0x3E80)
            self.assertEqual((profile.maximum, safe), (0x40E0, 0))
        self.assertEqual(first.response(0), 0x3E00)
        self.assertEqual(second.response(0), 0x3E40)

    def test_position_information_is_not_preserved(self):
        first = [0x40E0, 0x3F90]
        second = list(reversed(first))
        self.assertEqual(summarize(first, 7), summarize(second, 7))
        errors = [singleton(x[0], 7).response(covering_exponent(x[0], 7))
                  for x in (first, second)]
        self.assertEqual(errors, [0, 0x3E00])

    def test_all_seven_late_queries_recover_source_mask(self):
        for mask in range(128):
            source = [0x4280] + [((126 + k) << 7) if mask & (1 << k) else 0
                                   for k in range(7)]
            source.extend([0] * (128 - len(source)))
            profile = summarize(source)
            for k in range(7):
                anchor = singleton(0x42FE + (k << 7))
                combined = merge(profile, anchor)
                self.assertEqual(covering_exponent(combined.maximum, 127), k)
                self.assertEqual(combined.response(k) <= ((125 + k) << 7),
                                 not bool(mask & (1 << k)))


if __name__ == "__main__":
    unittest.main()
