"""Fixed collision and rejection of changed descriptors, coding and arithmetic."""

import copy
from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_monotone_controller import number
from audit_prepared_profile_collision import verify_witness
from probe_prepared_profile_collision import make_witness


class PreparedProfileCollisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.witness = make_witness()

    def test_complete_fixed_witness(self):
        result = verify_witness(self.witness)
        self.assertEqual(result["cases"], 6)
        self.assertEqual(result["unique_traces"], 5)
        self.assertEqual(result["specified_descriptor_relative_gap"], "10/9")

    def test_every_integer_rank_agrees(self):
        for receiver in self.witness["receivers"]:
            descriptor = receiver["descriptor"]
            self.assertEqual([number(word) for word in descriptor["F"]], [0, 1] + [Fraction(3, 2)] * 127)
            self.assertEqual([number(word) for word in descriptor["V"]], [1, Fraction(3, 4)] + [0] * 127)

    def test_pot_scale_and_halfway_code(self):
        for source in self.witness["sources"]:
            self.assertEqual(source["exponents"], [1, 0, 0, 0])
            self.assertEqual(source["codes"][:3], [0, 0, 4 if source["bits"] == 4 else 64])
            self.assertEqual([number(word) for word in source["residual_words"]], [1, Fraction(1, 2)] + [0] * 126)

    def test_current_prefix_does_not_universally_dominate_T2(self):
        for case in self.witness["cases"]:
            if case["receiver"] == "zero":
                self.assertEqual(number(case["full_T2"]), Fraction(9, 8))
                self.assertEqual(number(case["current_prefix"]["combined"]), Fraction(11, 8))
                self.assertLess(case["full_T2"], case["current_prefix"]["combined"])

    def reject_mutation(self, mutate):
        report = copy.deepcopy(self.witness)
        mutate(report)
        with self.assertRaises(ValueError):
            verify_witness(report)

    def test_changed_descriptor_is_rejected(self):
        self.reject_mutation(lambda report: report["receivers"][1]["descriptor"]["F"].__setitem__(64, 0))

    def test_changed_quantizer_code_or_scale_is_rejected(self):
        self.reject_mutation(lambda report: report["sources"][0]["codes"].__setitem__(0, 1))
        self.reject_mutation(lambda report: report["sources"][1]["exponents"].__setitem__(0, 0))

    def test_changed_receiving_output_is_rejected(self):
        self.reject_mutation(lambda report: report["cases"][0]["difference_words"].__setitem__(1, 0))

    def test_changed_native_operation_or_trace_reference_is_rejected(self):
        self.reject_mutation(lambda report: report["unique_traces"][0]["products"].__setitem__(0, 0))
        self.reject_mutation(lambda report: report["cases"][0]["contractions"]["original"]["trace_indices"].__setitem__(0, 2))

    def test_extra_reference_metadata_is_not_declared_runtime_information(self):
        self.assertFalse(self.witness["contract"]["verification_metadata_is_runtime_information"])
        self.assertEqual(self.witness["contract"]["runtime_receiving_information"],
                         "dimensions/types and pooled all-integer F/V only")


if __name__ == "__main__":
    unittest.main()
