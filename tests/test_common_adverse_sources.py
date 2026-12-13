"""Semantic controls; expected global eligibility comes from the hosted oracle."""

from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from adaptive_adverse_sources import magnitude_interval, quantize, representative


class AdverseTests(unittest.TestCase):
    def test_exact_positive_domain(self):
        for tolerance in (0, -1, True, 0.1):
            with self.assertRaises(ValueError):
                representative((0, 1), tolerance)
        with self.assertRaises(ValueError):
            representative((0, 1), F(1, 4), (2,))

    def test_harmless_zero_and_small_interval(self):
        row = representative((-F(1, 8), F(1, 8)), F(1, 4))
        self.assertIsNone(row["first_failure"])
        self.assertEqual(row["selected"], F(1, 8))
        self.assertEqual(quantize((0, 0), 7)["error"], 0)

    def test_signed_preimage(self):
        row = representative((-F(9, 8), -F(5, 8)), F(1, 4))
        self.assertLess(row["selected"], 0)
        self.assertEqual(abs(row["selected"]), row["selected_magnitude"])
        self.assertEqual(magnitude_interval((-2, 1)), (0, 2))

    def test_first_failure_of_fixed_half(self):
        row = representative((F(1, 2), F(1, 2)), F(1, 4))
        self.assertEqual(row["first_failure"], 0)
        self.assertEqual(row["selected"], F(1, 2))

    def test_rightmost_band_and_strict_thresholds(self):
        row = representative((F(5, 8), F(9, 8)), F(1, 4))
        self.assertEqual(row["first_failure"], 0)
        self.assertEqual(row["rightmost_band"]["high"], F(3, 4))
        self.assertTrue(row["rightmost_band"]["high_open"])
        self.assertTrue(all(row["selected_magnitude"] > o["required"] for o in row["obligations"]))

    def test_nearest_even_and_actual_cover(self):
        self.assertEqual(quantize((64, F(1, 2)), 127)["codes"], (64, 0))
        self.assertEqual(quantize((F(1, 2), F(1, 2)), 7)["error"], 0)
        with self.assertRaises(ValueError):
            quantize((1,), 0)

    def test_even_code_box_control(self):
        self.assertLessEqual(quantize((F(1, 2), F(5, 8)), 2)["error"], F(1, 4))
        self.assertGreater(quantize((F(1, 2), F(9, 8)), 2)["error"], F(1, 4))
        self.assertGreater(quantize((F(5, 8), 64), 127)["error"], F(1, 4))
        self.assertLessEqual(quantize((F(9, 8), 64), 127)["error"], F(1, 4))

    def test_one_signed_codebook_has_a_gap(self):
        self.assertLessEqual(quantize((F(1, 2), -F(509, 8)), 127, 128)["error"], F(1, 4))
        self.assertGreater(quantize((F(1, 2), -F(513, 8)), 127, 128)["error"], F(1, 4))
        self.assertGreater(quantize((-F(509, 8), 64), 127, 128)["error"], F(1, 4))
        self.assertLessEqual(quantize((-F(513, 8), 64), 127, 128)["error"], F(1, 4))


if __name__ == "__main__":
    unittest.main()
