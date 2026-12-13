"""Contract and directed counterexample checks; run on the bounded hosted CPU."""

from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tight_absmax_envelope import fp32_bridge_margin, worst_error


class TightAbsmaxTests(unittest.TestCase):
    def test_interior_scale_is_worse_than_largest(self):
        result = worst_error(((1, 1), (F(11, 10), F(13, 10))), 7)
        self.assertEqual(result.error, F(1, 11))
        self.assertEqual(result.witness, (1, F(14, 11)))
        self.assertGreater(result.error, F(1, 14))

    def test_scalar_owns_its_range(self):
        for interval in ((-3, 5), (1, 2), (0, 0)):
            result = worst_error((interval,), 127)
            self.assertEqual(result.error, 0)
            self.assertEqual(result.midpoint_tests, 0)

    def test_halfstep_attained(self):
        self.assertEqual(worst_error(((0, 1), (0, 1)), 127).error, F(1, 254))

    def test_empty_polygons_and_zero(self):
        self.assertEqual(worst_error(((0, 0), (2, 2)), 7).error, 0)
        self.assertEqual(worst_error(((0, 0), (0, 0)), 1).error, 0)

    def test_negative_sign_preimages(self):
        result = worst_error(((-1, -1), (-F(13, 10), -F(11, 10))), 7)
        self.assertEqual(result.error, F(1, 11))
        self.assertEqual(result.witness, (-1, -F(14, 11)))

    def test_even_code_bound_is_admitted(self):
        self.assertEqual(worst_error(((0, 1), (1, 1)), 2).error, F(1, 4))

    def test_native_counterexample_has_wide_margin(self):
        tolerance = F(3, 512)
        margin = fp32_bridge_margin(2)
        self.assertGreater(F(1, 127) - margin, tolerance)
        self.assertLess(F(1, 127 * 128) + margin, tolerance)

    def test_contract_rejections(self):
        for intervals, bound in (((), 7), (((2, 1),), 7), (((0, 1),), 0),
                                 (((0, 1),), True)):
            with self.assertRaises(ValueError):
                worst_error(intervals, bound)
        with self.assertRaises(ValueError):
            worst_error(((0, 1),), 7, source_relation="native")


if __name__ == "__main__":
    unittest.main()
