"""Semantic controls; the hosted independent oracle supplies the numerical audit."""

from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from guarded_dyadic_profiles import (
    actual_error, combine, decode, envelope, finite_identity_error, minimum_witness, summarize,
)


class EnvelopeTests(unittest.TestCase):
    def test_zero_and_radius_domain(self):
        profile = summarize([0, 0x8000], 7)
        self.assertEqual(envelope(profile, 0)["upper"], 0)
        for radius in (-1, 0.1, True):
            with self.assertRaises(ValueError):
                envelope(profile, radius)

    def test_equal_ordinary_profiles_need_different_guard_information(self):
        first = [0x40E1, 0x40E0, 0x40C0, 0x4080, 0]
        second = first[:-1] + [0x40D0]
        a, b = summarize(first, 7), summarize(second, 7)
        self.assertEqual(a.base, b.base)
        self.assertEqual((decode(a.guard), decode(b.guard)), (F(1,32), F(1,2)))
        self.assertEqual((envelope(a,F(1,16))["best"], envelope(b,F(1,16))["best"]), (0,F(7,16)))
        with self.assertRaises(ValueError):
            envelope(b, F(1,16), unguarded=True)

    def test_large_radius_needs_no_tolerance_assumption_or_fabricated_query(self):
        result = envelope(summarize([0x3F80],7), F(5,8))
        self.assertEqual(result["best"], 0)
        self.assertEqual(result["lower_reason"], "half-step-forces-zero")
        self.assertFalse(result["guard_used"])

    def test_bf16_qmax127_control_needs_no_extra_field(self):
        profile = summarize([0x42FF],127)
        guarded = envelope(profile,F(1,2))
        ordinary = envelope(profile,F(1,2),unguarded=True)
        self.assertEqual(guarded["best"],ordinary["best"])
        self.assertEqual(ordinary["lower_reason"],"bf16-qmax127-quantum")

    def test_odd_supremum_and_even_bound_are_distinct(self):
        odd = envelope(summarize([0x3F80],1),F(1,16))
        even = envelope(summarize([0x3FF0],2),F(5,8))
        self.assertEqual(odd["upper"],1)
        self.assertTrue(odd["upper_exact"])
        self.assertEqual(even["upper"],F(3,4))
        self.assertFalse(even["upper_exact"])

    def test_finite_source_gap_collapses_continuous_relaxation(self):
        profile = summarize([0x42FF],127)
        result = envelope(profile,F(1,4))
        self.assertEqual((result["best"],result["upper"]),(F(1,4),F(3,4)))
        self.assertEqual(finite_identity_error(profile,F(1,4)),F(1,2))
        self.assertIsNone(finite_identity_error(profile,F(1,2)))

    def test_guard_and_source_gap_merge(self):
        values = [0x0081,0xC0D0,0x40E1,0,0x4280]
        merged = combine(summarize(values[:2],7),summarize(values[2:],7))
        self.assertEqual(merged,summarize(reversed(values),7))
        witness = minimum_witness(values,F(1,16),7)
        self.assertTrue(all(abs(decode(w)-v)<=F(1,16) for w,v in zip(values,witness,strict=True)))
        self.assertEqual(actual_error(witness,7),envelope(merged,F(1,16))["best"])

    def test_heterogeneous_radius_query_cannot_use_position_free_state(self):
        first,second = [0x40E0,0x40D0],[0x40D0,0x40E0]
        self.assertEqual(summarize(first,7),summarize(second,7))
        self.assertEqual(actual_error([7,6],7),0)
        self.assertEqual(actual_error([F(13,2),7],7),F(1,2))


if __name__ == "__main__":
    unittest.main()
