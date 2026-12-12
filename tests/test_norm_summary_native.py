"""Boundary and evidence-corruption controls for exact upward envelopes."""

import copy
from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_norm_summary_native import binary, value, verify_family
from norm_summary_native import GAMMA, INF, TWO, envelope, family, multiply, operation, ratio_word, root_word, upward298


class UpwardEnvelopeTests(unittest.TestCase):
    def test_exact_normal_and_zero(self):
        self.assertEqual(upward298(1 << 298), 0x3F800000)
        self.assertEqual(upward298(0), 0)
        self.assertEqual(ratio_word(2), TWO)
        self.assertEqual(multiply(0x3F800000, GAMMA), GAMMA)

    def test_subnormal_ceiling_and_strict_dyadic_inequality(self):
        self.assertEqual(multiply(1, 0x3F000000), 1)
        self.assertEqual(multiply(1, 1), 1)
        self.assertEqual(upward298(2), 1)
        self.assertEqual(multiply(TWO, upward298(1)), 2)
        self.assertLess(upward298(2), multiply(TWO, upward298(1)))

    def test_normal_subnormal_boundary(self):
        self.assertEqual(operation("add", 0x007FFFFF, 1), 0x00800000)
        self.assertEqual(multiply(0x00800000, 0x3F000000), 0x00400000)
        self.assertEqual(operation("add", 0x00800000, 1), 0x00800001)

    def test_tiny_addend_above_largest_finite_overflows_upward(self):
        self.assertEqual(operation("add", 0x7F7FFFFF, 1), INF)
        self.assertEqual(binary("add", 0x7F7FFFFF, 1), INF)
        self.assertEqual(multiply(TWO, 0x7F000000), INF)

    def test_upward_roots_are_least_words(self):
        for numerator, denominator in ((2, 1), (123, 32), (3 * (5 << 124)**2, 1)):
            word = root_word(numerator, denominator)
            target = Fraction(numerator, denominator)
            self.assertLess(value(word - 1)**2, target)
            self.assertGreaterEqual(value(word)**2, target)
        self.assertEqual(root_word(0), 0)

    def test_undefined_and_negative_word_inputs_are_rejected(self):
        for left, right in ((0, INF), (INF, 0)):
            with self.assertRaises(ValueError):
                multiply(left, right)
            with self.assertRaises(ValueError):
                binary("multiply", left, right)
        for word in (0x80000000, 0x7FC00000, -1, True):
            with self.assertRaises(ValueError):
                operation("add", word, 0)
        for numerator, denominator in ((-1, 1), (1, 0)):
            with self.assertRaises(ValueError):
                root_word(numerator, denominator)

    def test_nonfinite_or_partial_zero_metadata_is_rejected(self):
        one = ratio_word(1)
        for coefficients, profiles in (([one, one, INF], [[one] * 3]),
                                        ([one] * 3, [[one, one, INF]]),
                                        ([one] * 3, [[one, 0, one]])):
            with self.assertRaises(ValueError):
                envelope(coefficients, profiles)

    def test_zero_receivers_and_signed_shape_indices(self):
        one = ratio_word(1)
        empty = envelope([one] * 3, [[0, 0, 0]])
        self.assertEqual((empty["T"], empty["grouped"], empty["groups"]), (0, 0, []))
        result = envelope([one] * 3, [[one, TWO, TWO], [one, ratio_word(3), ratio_word(3)]])
        self.assertEqual(result["groups"][0]["cell"], [-1, -1])
        self.assertTrue(result["dyadic_bound"])

    def test_small_families_have_headroom(self):
        for name in ("small-old", "small-new"):
            case = family(name)
            verify_family(case)
            self.assertTrue(case["late"]["headroom"])
            self.assertTrue(case["late"]["factor_two"])

    def test_overflow_family_is_safe_but_late_bound_is_vacuous(self):
        case = family("overflow")
        verify_family(case)
        self.assertEqual(case["base"]["grouped"], INF)
        self.assertEqual(case["late"]["grouped"], INF)
        self.assertFalse(case["late"]["factor_two"])
        self.assertTrue(case["early"]["headroom"])
        self.assertTrue(case["early_safe"] and case["late_safe"])

    def test_wrong_root_is_rejected(self):
        case = family("overflow")
        case["profiles"][1][2] ^= 1
        with self.assertRaisesRegex(ValueError, "root"):
            verify_family(case)

    def test_wrong_product_and_group_are_rejected(self):
        original = family("small-old")
        for field in ("product", "group"):
            case = copy.deepcopy(original)
            if field == "product":
                case["base"]["groups"][0]["products"][0] ^= 1
            else:
                case["base"]["groups"][0]["cell"][0] += 1
            with self.assertRaisesRegex(ValueError, "record"):
                verify_family(case)

    def test_wrong_headroom_flag_is_rejected(self):
        case = family("overflow")
        case["late"]["headroom"] = True
        with self.assertRaisesRegex(ValueError, "record"):
            verify_family(case)

    def test_scalar_rescaling_and_nondyadic_counterexamples(self):
        z = 0x7F000000
        self.assertEqual(multiply(GAMMA, multiply(TWO, z)), INF)
        self.assertEqual(value(multiply(TWO, multiply(GAMMA, z))), 1 << 112)
        self.assertGreater(value(multiply(1, 0x3FC00000)), Fraction(3, 2) * value(1))


if __name__ == "__main__":
    unittest.main()
