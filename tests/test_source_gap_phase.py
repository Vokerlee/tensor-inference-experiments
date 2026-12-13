"""Directed semantic controls for the frozen source-gap classification."""

from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from source_gap_phase import classify
from word_interval_envelopes import SourceFormat


class SourceGapTests(unittest.TestCase):
    def setUp(self):
        self.bf16 = SourceFormat(8, -126, 127)
        self.fp32 = SourceFormat(24, -126, 127)

    def test_bf16_boundary(self):
        result = classify(self.bf16, 127, F(3, 8))
        self.assertTrue(result.exceptional)
        self.assertEqual((result.critical, result.threshold, result.gap, result.successor),
                         (0, F(127, 2), F(1, 4), F(255, 4)))

    def test_matched_fp32_query(self):
        result = classify(self.fp32, 127, F(3, 8))
        self.assertFalse(result.exceptional)
        self.assertEqual(result.gap, F(1, 2**18))

    def test_left_band_edge_and_strictly_below(self):
        edge = F(1, 2) - F(1, 2**18)
        self.assertTrue(classify(self.fp32, 127, edge).exceptional)
        self.assertFalse(classify(self.fp32, 127, edge - self.fp32.quantum).exceptional)

    def test_halfstep_recomputes_grid(self):
        result = classify(self.fp32, 127, F(1, 2))
        self.assertEqual((result.critical, result.threshold), (1, 127))
        self.assertFalse(result.exceptional)

    def test_gradual_quantum_in_both_formats(self):
        for source in (self.bf16, self.fp32):
            result = classify(source, 127, 0)
            self.assertTrue(result.exceptional)
            self.assertEqual(result.gap, source.quantum)
            self.assertEqual(result.successor, 128 * source.quantum)

    def test_source_top_uses_admitted_successor(self):
        result = classify(self.bf16, 127, 2**120)
        self.assertTrue(result.exceptional)
        self.assertEqual(result.successor, result.source_maximum)
        self.assertGreater(64 * result.step, result.source_maximum)

    def test_all_safe_beyond_source_threshold(self):
        result = classify(self.bf16, 127, 2**121)
        self.assertFalse(result.exceptional)
        self.assertGreater(result.threshold, result.source_maximum)
        self.assertIsNone(result.successor)
        self.assertEqual(result.highest_cover, 122)

    def test_semantic_support_and_invalid_contracts(self):
        with self.assertRaises(ValueError):
            classify(self.fp32, 127, F(3, 8), source_relation="sparse")
        for bound, epsilon in ((2, 0), (127, -1)):
            with self.assertRaises(ValueError):
                classify(self.bf16, bound, epsilon)
        with self.assertRaises(ValueError):
            classify(SourceFormat(3, 0, 3), 7, 0)


if __name__ == "__main__":
    unittest.main()
