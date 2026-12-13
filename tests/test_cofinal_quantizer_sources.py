"""Semantic controls for the fixed-query critical-grid pruning candidate."""

from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cofinal_quantizer_sources import Acquisition, reduce_interval
from quantized_observation_fibres import encode
from word_interval_envelopes import SourceFormat


class CofinalSourceTests(unittest.TestCase):
    def setUp(self):
        self.bf16 = SourceFormat(8, -126, 127)

    def test_bf16_three_word_interval(self):
        result = reduce_interval(self.bf16, F(253, 4), F(255, 4), 127, F(3, 8))
        self.assertEqual(result["critical"], 0)
        self.assertEqual([x["point"] for x in result["representatives"]], [F(127, 2), F(255, 4)])
        self.assertEqual([x["failure"] for x in result["representatives"]], [0, 7])

    def test_a_scalar_unsafe_witness_poison(self):
        domain = SourceFormat(4, -1, 1)
        result = reduce_interval(domain, 1, 2, 3, 0)
        self.assertEqual(result["kind"], "poison")
        point = result["representatives"][0]["point"]
        self.assertGreater(encode((point,), 3).error, 0)

    def test_fine_source_quantum(self):
        delta = self.bf16.quantum
        result = reduce_interval(self.bf16, 0, delta, 127, 0)
        self.assertEqual(result["kind"], "safe")
        self.assertEqual(result["representatives"][0]["point"], delta)
        self.assertEqual(result["representatives"][0]["failure"], -132)

    def test_twice_quantum_critical_split(self):
        domain = SourceFormat(3, -1, 1)
        delta = domain.quantum
        result = reduce_interval(domain, 3 * delta, 4 * delta, 3, 0)
        self.assertEqual(result["cover"], result["critical"])
        self.assertEqual([x["point"] for x in result["representatives"]], [3 * delta, 4 * delta])

    def test_scalar_safe_constant_cover_above_critical(self):
        result = reduce_interval(self.bf16, 4, F(65, 16), 7, F(1, 16))
        self.assertEqual(result["kind"], "safe")
        self.assertGreater(result["cover"], result["critical"])
        self.assertEqual(len(result["representatives"]), 1)

    def test_negative_interval_and_zero(self):
        result = reduce_interval(self.bf16, F(-255, 4), F(-253, 4), 127, F(3, 8))
        self.assertEqual([x["point"] for x in result["representatives"]], [F(-127, 2), F(-255, 4)])
        self.assertEqual(reduce_interval(self.bf16, 0, 0, 127, 0)["kind"], "zero")

    def test_unrepresentable_fixed_grid_peak(self):
        queries = Acquisition(SourceFormat(2, 0, 2))
        self.assertEqual(queries.peak(F(2), F(4), 0).error, 0)
        peak = queries.peak(F(2), F(4), 1)
        self.assertEqual((peak.point, peak.error), (F(3), F(1)))

    def test_unsupported_source_contracts(self):
        with self.assertRaises(ValueError):
            reduce_interval(SourceFormat(3, 0, 3), 1, 8, 7, F(1, 16))
        with self.assertRaises(ValueError):
            reduce_interval(self.bf16, F(7, 4), 7, 7, F(1, 16), relation="sparse")
        with self.assertRaises(ValueError):
            reduce_interval(self.bf16, 0, 1, 2, 0)
        with self.assertRaises(ValueError):
            reduce_interval(self.bf16, 1, 0, 7, 0)


if __name__ == "__main__":
    unittest.main()
