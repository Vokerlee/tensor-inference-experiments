"""Boundary and refusal contracts; run only in the bounded hosted workflow."""

from copy import deepcopy
from fractions import Fraction
import unittest

from audit_binary_filter_observer import IntegerNative, audit_graph
from binary_filter_observer import FilterSpec, State
from filter_fraction_reference import Format, power
from probe_binary_filter_observer import native_graph, trace


class BinaryFilterContracts(unittest.TestCase):
    def test_expanded_input_alphabet_is_refused(self):
        candidate = FilterSpec(24, 3, 127)
        for observation in (Fraction(1, 4), -1, 2):
            with self.subTest(observation=observation), self.assertRaises(ValueError):
                candidate.step(State(0, 0), observation)

    def test_post_guard_initial_state_is_required(self):
        candidate = FilterSpec(24, 3, 127)
        for word, mode in ((candidate.lower_word, 1), (candidate.upper_word, 0)):
            with self.subTest(word=word, mode=mode), self.assertRaises(ValueError):
                candidate.initialize(word, mode)

    def test_reachable_counter_state_is_required(self):
        candidate = FilterSpec(24, 3, 127)
        for state in (State(24, 0), State(21, 1)):
            with self.subTest(state=state), self.assertRaises(ValueError):
                candidate.step(state, 1)

    def test_critical_midpoint_includes_equality(self):
        reference = Format(24, 127)
        candidate = FilterSpec(24, 3, 127)
        critical = reference.rounded(power(-24))
        results = []
        for word in (critical - 1, critical, critical + 1):
            path = trace(reference, candidate, word, 0, [1])
            results.append(path[-1][0])
            self.assertEqual(path[-1][1], path[-1][3])
        half = reference.rounded(Fraction(1, 2))
        self.assertEqual(results, [half, half, half + 1])

    def test_opposite_tie_parities(self):
        reference = Format(8, 127)
        independent = IntegerNative(8, 127, 3)
        half = reference.rounded(Fraction(1, 2))
        for numerator, expected in ((257, half), (259, half + 2)):
            value = Fraction(numerator, 512)
            self.assertEqual(reference.rounded(value), expected)
            self.assertEqual(independent.rounded((numerator, -9)), expected)

    def test_initial_retained_mode_is_not_a_free_bit(self):
        reference = Format(24, 127)
        candidate = FilterSpec(24, 3, 127)
        word = reference.rounded(Fraction(3, 8))
        low, high = (candidate.initialize(word, mode) for mode in (0, 1))
        self.assertEqual(low.magnitude, high.magnitude)
        self.assertNotEqual(low.mode, high.mode)

    def test_subnormal_contract_is_not_silently_removed(self):
        with self.assertRaises(ValueError):
            FilterSpec(24, 3, 24)

    def test_independent_auditor_rejects_corrupted_native_word(self):
        graph = native_graph("unit-p3-h3", 3, 3, 6)
        self.assertEqual(audit_graph(graph)["minimum"], 6)
        corrupted = deepcopy(graph)
        corrupted["rows"][0][3] += 1
        with self.assertRaisesRegex(ValueError, "Native transition mismatch"):
            audit_graph(corrupted)


if __name__ == "__main__":
    unittest.main()
