"""Analytical anchors and corruption controls for the fixed summary protocol."""

import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_norm_summary import check_native, check_result, integer_word
from norm_summary_bounds import Prepared, collision, evaluate, fp32_word, ordered_trace, rn32, ternary_vector, violations


def example(u=4, expanded=False):
    source, columns = collision(u, expanded=expanded)
    return source, columns, evaluate(source, Prepared.of(columns))


class NormSummaryTests(unittest.TestCase):
    def test_exact_information_collision(self):
        source, columns, old = example()
        _, _, new = example(expanded=True)
        self.assertEqual(old["global_norms"], new["global_norms"])
        self.assertEqual(old["global_norms"], [64, 4, 64])
        self.assertEqual(old["T_squared"], 16)
        self.assertEqual(old["R_squared"], 256)
        self.assertEqual((old["actual_squared"], new["actual_squared"]), (16, 256))
        check_result(source, columns, old)

    def test_sharp_cube_root_ratio(self):
        source, columns, result = example(2)
        self.assertEqual(result["R_squared"]**3, len(source)**2 * result["T_squared"]**3)
        self.assertEqual(violations(len(source), result), [])
        check_result(source, columns, result)

    def test_grouping_recovers_two_distinct_shapes(self):
        source, columns, result = example()
        self.assertEqual(len(result["groups"]), 2)
        self.assertEqual(result["grouped_squared"], result["T_squared"])
        check_result(source, columns, result)

    def test_same_shape_can_share_one_summary(self):
        source, columns = [1, 0], [[1, 0], [0, 1]]
        result = evaluate(source, Prepared.of(columns))
        self.assertEqual(len(result["groups"]), 1)
        self.assertEqual(result["T_squared"], result["grouped_squared"])
        check_result(source, columns, result)

    def test_cancellation_is_not_confused_with_envelope(self):
        source, columns = [1, -1], [[1, 1], [2, 2]]
        result = evaluate(source, Prepared.of(columns))
        self.assertEqual(result["actual_squared"], 0)
        self.assertEqual(result["T_squared"], 16)
        check_result(source, columns, result)

    def test_zero_receivers_have_no_shape_bin(self):
        source, columns = [1, -1], [[0, 0], [0, 0]]
        result = evaluate(source, Prepared.of(columns))
        self.assertEqual(result["groups"], [])
        self.assertEqual(result["T_squared"], result["R_squared"])
        self.assertEqual(violations(2, result), [])
        check_result(source, columns, result)

    def test_corrupted_global_descriptor_is_rejected(self):
        source, columns, result = example()
        result["global_norms"][2] += 1
        with self.assertRaisesRegex(ValueError, "global_norms"):
            check_result(source, columns, result)

    def test_corrupted_group_bucket_is_rejected(self):
        source, columns, result = example()
        result["groups"][0][0] += 1
        with self.assertRaisesRegex(ValueError, "groups"):
            check_result(source, columns, result)

    def test_too_small_bound_is_rejected(self):
        source, columns, result = example()
        result["T_squared"] = 0
        self.assertIn("receiving", violations(len(source), result))
        with self.assertRaisesRegex(ValueError, "T_squared"):
            check_result(source, columns, result)

    def test_ternary_encoding(self):
        self.assertEqual(ternary_vector(2, 0), [-1, -1])
        self.assertEqual(ternary_vector(2, 1), [0, -1])
        self.assertEqual(ternary_vector(2, 8), [1, 1])
        with self.assertRaises(ValueError):
            ternary_vector(2, 9)

    def test_fixed_native_words_and_corruption(self):
        for expanded, expected in ((False, [0x40800000, 0x40800000]),
                                   (True, [0x40800000, 0x41800000])):
            source, columns = collision(4, expanded=expanded)
            case = dict(source=source, columns=columns, rn32_trace=ordered_trace(source, columns))
            self.assertEqual(check_native(case), expected)
            broken = copy.deepcopy(case)
            broken["rn32_trace"][0]["primitives"][0][0] ^= 1
            with self.assertRaisesRegex(ValueError, "trace"):
                check_native(broken)

    def test_finite_codec_domain(self):
        self.assertEqual(fp32_word(rn32(-0.0)), 0x80000000)
        self.assertEqual(fp32_word(rn32(2**-149)), 1)
        self.assertEqual(fp32_word(rn32(1 + 2**-24)), 0x3F800000)
        for value in (float("inf"), float("nan"), 1e100):
            with self.assertRaises(ValueError):
                rn32(value)
        with self.assertRaises(ValueError):
            integer_word(-1)

    def test_invalid_vector_domains(self):
        for columns in ([], [[]], [[1], [1, 2]], [[True]]):
            with self.assertRaises(ValueError):
                Prepared.of(columns)
        with self.assertRaises(ValueError):
            evaluate([], Prepared.of([[1]]))


if __name__ == "__main__":
    unittest.main()
