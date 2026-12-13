"""Semantic controls; the hosted independent auditor verifies the full family."""

from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from adaptive_adverse_sources import quantize
from probe_finite_source_composition import all_plans, models, neighbors, normalized, plan_table, optimum


class FiniteSourceTests(unittest.TestCase):
    def test_source_domain(self):
        with self.assertRaises(ValueError):
            normalized(1,1)
        self.assertTrue(normalized(0,8)["exact"])
        with self.assertRaises(ValueError):
            neighbors(0,8)

    def test_bf16_three_consecutive_values(self):
        self.assertEqual(neighbors(F(127,2),8),(F(253,4),F(255,4)))
        self.assertTrue(normalized(F(253,4),8)["exact"])
        self.assertFalse(normalized(F(1017,16),8)["exact"])

    def test_power_boundary_neighbors(self):
        self.assertEqual(neighbors(64,8),(F(255,4),F(129,2)))
        self.assertEqual(neighbors(1,4),(F(15,16),F(9,8)))

    def test_real_witness_has_more_source_bits(self):
        self.assertFalse(normalized(F(1017,16),8)["exact"])
        self.assertTrue(normalized(F(1017,16),24)["exact"])

    def test_pair_error_table(self):
        errors=[(quantize((F(1,2),z),127)["error"],quantize((z,64),127)["error"])
                for z in (F(253,4),F(127,2),F(255,4))]
        self.assertEqual(errors,[(F(1,4),F(1,4)),(0,F(1,2)),(F(1,2),F(1,4))])

    def test_real_witness_breaks_both_pairs(self):
        z=F(1017,16)
        self.assertGreater(quantize((F(1,2),z),127)["error"],F(3,8))
        self.assertGreater(quantize((z,64),127)["error"],F(3,8))

    def test_internal_underfill_and_exact_fallback(self):
        self.assertEqual(len(all_plans()),12)
        self.assertEqual(optimum(plan_table([False]*7)),3)
        self.assertEqual(optimum(plan_table([True]*7)),2)

    def test_source_precision_changes_gap_width(self):
        bank={m["id"]:m for m in models()}
        self.assertEqual(bank["p8/q127/a0"]["gap"],F(1,4))
        self.assertEqual(bank["p8/q7/a0"]["gap"],F(1,64))
        self.assertLess(bank["p24/q127/a0"]["gap"],bank["p8/q127/a0"]["gap"])


if __name__=="__main__":
    unittest.main()
