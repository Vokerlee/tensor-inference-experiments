"""Semantic controls for source admission, native quantum and exact envelopes."""

from fractions import Fraction as F
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from word_interval_envelopes import SourceFormat, power, worst_error


class WordIntervalTests(unittest.TestCase):
    def setUp(self):
        self.bf = SourceFormat(8, -126, 127)

    def test_native_inward_trimming(self):
        self.assertEqual(self.bf.trim(F(509, 4), F(511, 4)), (F(255, 2),) * 2)
        self.assertEqual(self.bf.trim(F(-511, 4), F(-509, 4)), (F(-255, 2),) * 2)
        with self.assertRaises(ValueError):
            self.bf.trim(F(25451, 200), F(25452, 200))

    def test_quantum_and_top_range(self):
        for source in (self.bf, SourceFormat(24, -126, 127)):
            self.assertTrue(source.contains(source.quantum))
            self.assertFalse(source.contains(source.quantum / 2))
            top = source.largest_units * source.quantum
            self.assertEqual(source.floor_native(top * 2), top)
            self.assertIsNone(source.ceil_native(top * 2))

    def test_unique_and_independent_anchors(self):
        interval = (F(253, 4), F(255, 4))
        self.assertEqual(worst_error(self.bf, [interval], 127)["error"], F(1, 4))
        self.assertEqual(worst_error(self.bf, [interval, interval], 127)["error"], F(1, 2))

    def test_relation_and_precision_are_admission_conditions(self):
        for relation in ("locked", "unverified"):
            with self.assertRaises(ValueError):
                worst_error(self.bf, [(F(0), F(1))], 127, source_relation=relation)
        for source, bound in ((SourceFormat(3, -1, 1), 5), (self.bf, 2)):
            with self.assertRaises(ValueError):
                worst_error(source, [(F(0), F(1))], bound)

    def test_subnormal_grid_regimes(self):
        source = SourceFormat(3, -1, 1)
        delta = source.quantum
        self.assertEqual(worst_error(source, [(delta, delta)], 3)["error"], 0)
        self.assertEqual(worst_error(source, [(delta, 3 * delta)], 1)["error"], delta)
        self.assertEqual(worst_error(source, [(2 * delta, 3 * delta)], 1)["error"], delta)

    def test_sign_and_numeric_zero(self):
        interval = (F(253, 4), F(255, 4))
        self.assertEqual(worst_error(self.bf, [(-interval[1], -interval[0])], 127)["error"], F(1, 4))
        result = worst_error(self.bf, [(F(0), F(0))] * 3, 127)
        self.assertEqual((result["error"], result["cover"], result["anchor_class"]), (0, None, "zero"))

    def test_point_source_matches_literal_quantization(self):
        for values in ((F(1, 2), F(64)), (F(253, 4), F(255, 4)), (F(-255, 4), F(1, 2))):
            maximum = max(map(abs, values))
            exponent = -140
            while 127 * power(exponent) < maximum:
                exponent += 1
            step = power(exponent)
            expected = max(abs(x - round(x / step) * step) for x in values)
            self.assertEqual(worst_error(self.bf, [(x, x) for x in values], 127)["error"], expected)

    def test_invalid_or_non_native_endpoints(self):
        for intervals in ([], [(F(1), F(0))], [(F(509, 4), F(511, 4))]):
            with self.assertRaises(ValueError):
                worst_error(self.bf, intervals, 127)


if __name__ == "__main__":
    unittest.main()
