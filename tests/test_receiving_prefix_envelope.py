"""Fixed analytical, codec and bounded-acquisition controls before real data."""

from fractions import Fraction
from itertools import product as cartesian
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_receiving_prefix_envelope import additions, ceiling, integer149, products, root_ceiling
from norm_summary_native import EDGE_WORDS, INF, operation, ratio_word
from prefix_pilot_arrays import pad_integer_rows, upward_add, upper_words
from receiving_prefix_envelope import (dyadic_ranks, exact_query, native_query, prepare,
                                      scaled_word, three_norm_query)
from sana_prefix_source import TOTAL_BYTES, quantize, read_range


class PrefixEnvelopeTests(unittest.TestCase):
    def test_sharp_lp_against_every_quarter_grid_vector(self):
        columns = ((4, -1, 0), (3, 3, -3))
        profile = prepare(columns, 0)
        vectors = list(cartesian(range(-4, 5), repeat=3))
        self.assertEqual(len(vectors), 729)
        for quarter_sum in range(13):
            observed = max((max(abs(sum(x * w for x, w in zip(vector, column))) for column in columns)
                            for vector in vectors if sum(map(abs, vector)) <= quarter_sum), default=0)
            result = exact_query(profile, ratio_word(1), ratio_word(quarter_sum, 4))
            self.assertEqual(Fraction(result["phi"], 1 << 149), Fraction(observed, 4))
            self.assertLessEqual(result["phi"], result["combined"])
            self.assertLessEqual(result["combined"]**2, 2 * result["phi"]**2)

    def test_maximum_prefix_is_not_always_concave(self):
        profile = prepare(((4, 0, 0), (3, 3, 3)), 0)
        curve = [max(prefix[rank] for prefix in profile.prefixes) for rank in range(4)]
        self.assertEqual(curve, [0, 4, 6, 9])
        self.assertGreater(curve[3] - curve[2], curve[2] - curve[1])

    def test_chord_can_undershoot(self):
        profile = prepare(((4, 4, 0, 0),), 0)
        sharp = exact_query(profile, ratio_word(1), ratio_word(2))["phi"]
        chord = Fraction(4) + Fraction(8 - 4, 4 - 1)
        self.assertLess(chord, Fraction(sharp, 1 << 149))

    def test_endpoints_caps_and_effective_maximum(self):
        profile = prepare(((4, 3, 2, 1),), 0)
        for a, s, expected in ((1, 1, 4), (1, 2, 7), (1, 4, 10), (1, 100, 10), (8, 1, 4)):
            ideal = exact_query(profile, ratio_word(a), ratio_word(s))
            self.assertEqual(scaled_word(ideal["phi"], -149), ratio_word(expected))
            native = native_query(profile, ratio_word(a), ratio_word(s))
            self.assertGreaterEqual(native["combined"], ratio_word(expected))

    def test_zero_certificate_precedes_overflowing_metadata(self):
        profile = prepare(((1 << 127,) * 128,), 0)
        self.assertEqual(profile.maximum_words[-1], INF)
        self.assertEqual(native_query(profile, 0, 0), dict(step=0, left=0, combined=0))
        self.assertEqual(native_query(profile, ratio_word(1), 0)["combined"], 0)
        # A finite real result need not have finite unscaled prepared FP32 sums.
        ideal = exact_query(profile, ratio_word(1, 1 << 127), ratio_word(128, 1 << 127))
        self.assertEqual(scaled_word(ideal["phi"], -149), ratio_word(128))
        self.assertEqual(native_query(profile, ratio_word(1, 1 << 127), ratio_word(128, 1 << 127))["combined"], INF)

    def test_fixed_holder_separation_family(self):
        profile = prepare(((1,) * 64, (8,) + (0,) * 63), 0)
        ideal = exact_query(profile, ratio_word(1), ratio_word(8))
        self.assertEqual(ideal["combined"], 8 << 149)
        self.assertEqual(native_query(profile, ratio_word(1), ratio_word(8))["combined"], ratio_word(8))
        self.assertEqual(three_norm_query(profile, ratio_word(1), ratio_word(8), root_ceiling(8, 0)), ratio_word(8))
        # The hand all-p collapsed-norm optimum is 8*sqrt(8); this point check
        # is not an executable proof over the continuum of p values.
        self.assertGreater(root_ceiling(512, 0), ratio_word(8))

    def test_physical_profile_payload_sizes(self):
        self.assertEqual(dyadic_ranks(128), (1, 2, 4, 8, 16, 32, 64, 128))
        self.assertEqual(len(dyadic_ranks(256)), 9)
        self.assertEqual(dyadic_ranks(3), (1, 2, 3))

    def test_partial_physical_chunk_preserves_python_integer_zeros(self):
        chunk = np.array([[1 << 80] * 128 for _ in range(32)], dtype=object)
        padded = pad_integer_rows(chunk)
        self.assertTrue(all(type(value) is int for value in padded.flat))
        self.assertTrue(all(value == 0 for value in padded[32:].flat))
        profile = prepare(padded.T.tolist(), -80)
        self.assertEqual(profile.maximum_words[-1], ratio_word(32))

    def test_finite_native_remainders_and_minimum(self):
        profile = prepare(((9, 3, 1, 0), (4, 4, 4, 4)), -3)
        for a in (ratio_word(1, 7), ratio_word(3, 8), 1):
            for s in (a, operation("add", a, a), operation("add", operation("add", a, a), 1)):
                ideal = exact_query(profile, a, s)
                native = native_query(profile, a, s)
                self.assertGreaterEqual(native["combined"], scaled_word(ideal["phi"], -152))
                self.assertEqual(native["combined"], min(native["step"], native["left"]))

    def test_every_fixed_edge_product_and_addition_has_two_oracles(self):
        left, right = np.meshgrid(np.array(EDGE_WORDS, dtype=np.uint32), np.array(EDGE_WORDS, dtype=np.uint32))
        for kind, independent in (("multiply", products(left, right)), ("add", additions(left, right))):
            expected = np.array([operation(kind, int(a), int(b)) for a, b in zip(left.flat, right.flat)], dtype=np.uint32).reshape(left.shape)
            np.testing.assert_array_equal(independent, expected)
            if kind == "multiply":
                actual = upper_words(left.view(np.float32).astype(np.float64) * right.view(np.float32).astype(np.float64))
            else:
                # The array source helper has a finite-tree contract. Overflow
                # is retained by scalar native references, not passed here.
                finite = expected < INF
                actual = upward_add(left[finite], right[finite])
                expected = expected[finite]
            np.testing.assert_array_equal(actual, expected)

    def test_least_words_and_roots_use_exact_neighbours(self):
        for integer, exponent in ((1, -298), (3, -150), (123, -5), (1, 128), (17, -8)):
            self.assertEqual(ceiling(integer, exponent), scaled_word(integer, exponent))
            word = root_ceiling(integer, exponent)
            self.assertLess(Fraction(integer149(word - 1)**2, 1 << 298), Fraction(integer) * Fraction(2)**exponent)
            self.assertGreaterEqual(Fraction(integer149(word)**2, 1 << 298), Fraction(integer) * Fraction(2)**exponent)

    def test_pot_boundary_and_ties_are_rne(self):
        source = np.zeros((1, 32, 1, 3), dtype=np.float32)
        source[0, 0, 0] = (7, 7.03125, 0)
        source[0, 1:5, 0, 0] = (.5, 1.5, 2.5, -1.5)
        reconstructed, exponents = quantize(source, 4)
        np.testing.assert_array_equal(exponents, [[[0, 1, 0]]])
        np.testing.assert_array_equal(reconstructed[0, 1:5, 0, 0], [0, 2, 2, -2])
        for raw, expected in ((0x3F808000, 0x3F800000), (0x3F818000, 0x3F820000)):
            word = np.uint32(raw)
            rounded = (word + np.uint32(0x7FFF) + ((word >> 16) & 1)) & np.uint32(0xFFFF0000)
            self.assertEqual(int(rounded), expected)

    def test_bad_metadata_and_words_are_rejected(self):
        for columns in ((), ((1,), (1, 2)), ((True,),)):
            with self.assertRaises(ValueError):
                prepare(columns, 0)
        for a in (-1, INF, 0x80000000, True):
            with self.assertRaises(ValueError):
                native_query(prepare(((1,),), 0), a, ratio_word(1))


class BoundedRangeTests(unittest.TestCase):
    class Response:
        def __init__(self, *, status=206, length=8, data=b"12345678", content_range=None):
            self.status = status
            self.headers = {"Content-Length": str(length), "Content-Range": content_range or f"bytes 0-7/{TOTAL_BYTES}"}
            self.data = data
            self.read_limit = None

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self, limit):
            self.read_limit = limit
            return self.data[:limit]

    def test_exact_bounded_response(self):
        response = self.Response()
        calls = []
        def opener(request, timeout):
            calls.append((request.get_header("Range"), timeout))
            return response
        self.assertEqual(read_range("https://example.invalid/model", 0, 7, maximum=8, opener=opener), b"12345678")
        self.assertEqual(calls, [("bytes=0-7", 20)])
        self.assertEqual(response.read_limit, 9)

    def test_ignored_range_and_wrong_lengths_abort_without_full_fallback(self):
        for response in (self.Response(status=200), self.Response(length=9), self.Response(data=b"short"),
                         self.Response(data=b"123456789"), self.Response(content_range="bytes 8-15/100")):
            calls = []
            def opener(*args, **kwargs):
                calls.append(1)
                return response
            with self.assertRaises(ValueError):
                read_range("https://example.invalid/model", 0, 7, maximum=8, opener=opener)
            self.assertEqual(calls, [1])

    def test_budget_is_checked_before_network(self):
        with self.assertRaises(ValueError):
            read_range("https://example.invalid/model", 0, TOTAL_BYTES - 1, maximum=2 * 1024**2)


if __name__ == "__main__":
    unittest.main()
