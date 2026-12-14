"""Independent source, tie, certificate and initial-state contracts."""

from copy import deepcopy
from fractions import Fraction
import unittest

from audit_count_guard_words import audit_forward
from audit_filter_words import audit_word
from filter_fraction_reference import Format
from filter_interval_observer import ConstructionLimit, QueryBudget
from filter_word_certificate import WordCertificate, count_sources, rational_preimage
from guard_word_paths import hamming_bounds
from probe_count_guard_words import forward_control
from ratio_native_reference import RatioNative, rational_in_preimage


class CountWordContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        native = Format(3, 6)
        sources = count_sources(native, 1)
        builder = WordCertificate(3, 6, 3, [native.value(word) for word in sources])
        cls.record = dict(name="small", precision=3, bias=6, lower_power=3,
                          source_precision=3, source_bias=6, count=1, encoder="division",
                          source_words=sources, **builder.construct([1, 1, 0, 1, 1, 0]))

    def test_source_graphs_have_distinct_native_results(self):
        native, independent = Format(8, 127), RatioNative(8, 127, 3)
        for encoder, expected in (("division", Fraction(225, 256)), ("reciprocal", Fraction(226, 256))):
            words = count_sources(native, 25, encoder)
            self.assertEqual(words, [independent.source(25, k, encoder) for k in range(26)])
            self.assertEqual(native.value(words[22]), expected)
            self.assertEqual(words[25], native.unit)

    def test_source_preimage_ties_and_parity_shortcut_refusal(self):
        for precision in (8, 24):
            self.assertTrue(rational_in_preimage(447, 512, precision, 8, 3))
            self.assertTrue(rational_in_preimage(449, 512, precision, 8, 3))
            self.assertFalse(rational_in_preimage(451, 512, precision, 8, 3))
        self.assertTrue(rational_in_preimage(450, 512, 8, 8, 3))
        self.assertFalse(rational_in_preimage(450, 512, 24, 8, 3))
        with self.assertRaisesRegex(ValueError, "r=h"):
            rational_preimage(3, 3, 3)

    def test_complete_native_word_certificate_and_empty_word(self):
        self.assertTrue(audit_word(self.record)["feasible"])
        builder = WordCertificate(3, 6, 3, [0, 1])
        empty = dict(self.record, **builder.construct([]))
        self.assertTrue(audit_word(empty)["feasible"])

    def test_cap_is_inconclusive_and_does_not_assert_impossibility(self):
        builder = WordCertificate(3, 6, 3, [0, 1], query_limit=1)
        with self.assertRaises(ConstructionLimit):
            builder.construct([1, 1, 0, 1, 1, 0])
        partial = dict(self.record, **builder.partial("Per-word native transition query cap reached"))
        partial.pop("feasible")
        result = audit_word(partial)
        self.assertEqual(result["status"], "inconclusive")
        self.assertNotIn("feasible", result)

    def test_missing_source_and_missing_preimage_are_rejected(self):
        bad = deepcopy(self.record)
        bad["source_words"].pop()
        with self.assertRaisesRegex(ValueError, "Source encoding"):
            audit_word(bad)
        bad = deepcopy(self.record)
        bad["steps"][0].pop()
        with self.assertRaisesRegex(ValueError, "Missing preimage"):
            audit_word(bad)

    def test_initial_high_context_cannot_be_replaced_by_zero(self):
        record = forward_control(8, 9, "division", Fraction(7, 16), 1,
                                 [0, 0, 8, 0, 0], QueryBudget())
        modes = audit_forward(record)
        self.assertEqual(modes, [1, 1, 0, 1, 1, 0])
        self.assertEqual(hamming_bounds(modes[1:], initial_mode=1, forbidden=[0, *modes])["minimum"], 0)
        record["initial"] = [0, 0]
        with self.assertRaisesRegex(ValueError, "initial state"):
            audit_forward(record)


if __name__ == "__main__":
    unittest.main()
