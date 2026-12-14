"""Boundary and refusal contracts; the full finite campaign runs separately."""

from copy import deepcopy
import unittest

from audit_cohort_graph import certificate, counterexample, cube, layout
from audit_cohort_native import audit_native, rounded
from native_cohort_arithmetic import fp8_source, primitive
from native_cohort_work import canonical_layout, count_certificates, cube_record, matching_extrema


class NativeCohortContracts(unittest.TestCase):
    def test_exact_native_and_actual_unsafe_conversion(self):
        safe = audit_native(primitive((1, 1), "e4m3fn"))
        unsafe = audit_native(primitive((0, 0), "e5m2"))
        self.assertEqual(safe["reference_word"], 0x43800000)
        self.assertEqual(unsafe["reference_word"], 0x43800200)
        self.assertNotEqual(unsafe["reference_word"], unsafe["forced_word"])

    def test_integer_rounding_ties(self):
        self.assertEqual(rounded(16777217, 0), 0x4B800000)
        self.assertEqual(rounded(16777219, 0), 0x4B800002)

    def test_encoder_refuses_unmodeled_domain(self):
        with self.assertRaises(ValueError):
            fp8_source(1.1, "e4m3fn")
        with self.assertRaises(ValueError):
            primitive((True, 1), "e4m3fn")

    def test_capacity_is_part_of_the_program(self):
        record = primitive((1, 1), "e5m2")
        record["adaptive"]["split"] = 128
        with self.assertRaisesRegex(ValueError, "native K"):
            audit_native(record)

    def test_matching_extrema_account_for_isolates_and_weights(self):
        record = cube_record(5, [[0, 1, 5], [2, 3, 1]])
        actual = cube(record)
        self.assertEqual(actual[4], [1, 6])
        self.assertEqual([matching_extrema([5, 1], 1, m) for m in range(6)], actual)
        self.assertEqual(matching_extrema([], 0, 0), [0, 0])

    def test_cover_is_a_checkable_maximality_certificate(self):
        record = cube_record(4, [[0, 1, 1], [1, 2, 1], [2, 3, 1]])
        self.assertEqual(certificate(4, record["edges"], record["certificate"]), 2)
        broken = deepcopy(record["certificate"])
        broken["cover"] = []
        with self.assertRaisesRegex(ValueError, "cover size"):
            certificate(4, record["edges"], broken)

    def test_source_layout_aliases_cannot_be_substituted(self):
        record = canonical_layout(3, 3, 128)
        self.assertEqual(layout(record)["source_cells"], 9)
        record["occurrences"][0]["cells"][0] = 8
        with self.assertRaisesRegex(ValueError, "source aliases"):
            layout(record)

    def test_positive_threshold_is_not_exact_amount_or_general_graph_rule(self):
        record = cube_record(6, [[a, b, 1] for a in range(3) for b in range(3, 6)])
        self.assertEqual(cube(record)[4][0], 3)
        self.assertEqual(4 - 6 + len(record["certificate"]["matching"]), 1)
        triangle = cube_record(3, [[0, 1, 1], [0, 2, 1], [1, 2, 1]])
        self.assertEqual(cube(triangle)[2][0], 1)
        with self.assertRaises(ValueError):
            count_certificates(3, triangle["certificate"])
        with self.assertRaisesRegex(ValueError, "fully safe request"):
            counterexample(3, triangle["edges"], 2, [0, 1])


if __name__ == "__main__":
    unittest.main()
