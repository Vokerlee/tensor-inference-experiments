"""Rounding-cell, strict-covering, fallback and observation-boundary controls."""

from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quantized_observation_fibres import constant_box, encode, joint_certificate


class FibreTests(unittest.TestCase):
    def test_numeric_zero(self):
        result = joint_certificate([(0, 0)] * 3, 7, 0)
        self.assertTrue(result.certified)
        self.assertEqual((result.mode, result.header, result.decoded), ("low", None, (0, 0, 0)))

    def test_singleton_exact_fallback(self):
        value = F(253, 4)
        result = joint_certificate([(value, value)], 7, F(1, 8))
        self.assertEqual((result.certified, result.mode, result.decoded), (True, "exact", (value,)))

    def test_strict_covering_face(self):
        self.assertFalse(constant_box([(F(3, 2), F(3, 2)), (F(3, 2), F(2))], 3).constant)
        result = joint_certificate([(F(3, 2), F(3, 2)), (F(7, 4), F(2))], 3, F(1, 2))
        self.assertEqual((result.certified, result.mode, result.decoded), (True, "low", (2, 2)))

    def test_even_code_tie_cell_endpoints(self):
        result = joint_certificate([(F(3, 2), F(5, 2)), (F(5, 2), F(5, 2))], 3, F(1, 2))
        self.assertTrue(result.certified)
        self.assertEqual(result.decoded, (2, 2))
        self.assertFalse(joint_certificate([(F(3, 2), F(5, 2)), (F(5, 2), F(5, 2))], 3, F(49, 100)).certified)

    def test_finite_error_refinement_is_masked(self):
        box = [(F(253, 4), F(255, 4))]
        for budget in (F(1, 4), F(3, 8), F(1, 2)):
            self.assertFalse(joint_certificate(box, 127, budget).certified)
        self.assertNotEqual(encode([F(253, 4)], 127).decoded, encode([F(255, 4)], 127).decoded)

    def test_decoded_constancy_does_not_export_raw_ema(self):
        result = joint_certificate([(F(1), F(129, 128))], 7, F(1, 8))
        self.assertTrue(result.certified)
        self.assertEqual(result.decoded, (1,))
        self.assertNotEqual(F(1, 2), F(129, 256))

    def test_even_and_asymmetric_fibres_can_be_nonconvex(self):
        left, right, middle = ([F(5, 8), F(9, 8)], [F(3, 4)] * 2, [F(11, 16), F(15, 16)])
        self.assertEqual(encode(left, 2).decoded, encode(right, 2).decoded)
        self.assertNotEqual(encode(left, 2).decoded, encode(middle, 2).decoded)
        a = encode([F(-127, 2), F(-257, 4)], 127, 128)
        b = encode([F(-255, 4)] * 2, 127, 128)
        c = encode([F(-509, 8), F(-64)], 127, 128)
        self.assertEqual(a.decoded, b.decoded)
        self.assertNotEqual(a.decoded, c.decoded)

    def test_invalid_queries(self):
        for box, bound, budget in (([], 7, 0), ([(1, 0)], 7, 0), ([(0, 1)], 2, 0), ([(0, 1)], 7, -1)):
            with self.assertRaises(ValueError):
                joint_certificate(box, bound, budget)


if __name__ == "__main__":
    unittest.main()
