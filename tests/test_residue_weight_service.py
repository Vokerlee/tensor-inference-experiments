"""Finite arithmetic, compact expansion and deferred-reduction equivalence."""

import numpy as np
import pytest

from residue_weight_service import (
    Operations, compact_weights, delay_output_modulo, expand_weights,
    fold_interval, folded_modulo, input_line, inverse_line, separable, weight_line,
)
from residue_winograd_range import A, B, H, MODULI, centered


def test_straight_line_transforms_match_all_basis_coefficients():
    for size, line, matrix in ((6, input_line, B), (3, weight_line, H), (6, inverse_line, A)):
        basis = np.eye(size, dtype=np.int64)
        actual = line(basis, Operations())
        np.testing.assert_array_equal(actual, basis @ matrix.T)


def test_compact_residue_kernels_expand_to_original_prepared_weights():
    rng = np.random.default_rng(2026120918)
    weights = rng.integers(-127, 128, (3, 32, 3, 3), dtype=np.int8)
    for modulus in MODULI:
        ops = Operations()
        compact = compact_weights(weights, modulus)
        actual = expand_weights(compact, modulus, ops)
        expected = centered((H @ weights.astype(np.int64) @ H.T) * pow(576, -1, modulus), modulus)
        np.testing.assert_array_equal(actual, expected)
        assert compact.nbytes * 4 == actual.nbytes
        assert ops.counts["add_sub"] == 72 * 3 * 32
        assert ops.counts["shift"] == 72 * 3 * 32


def test_delayed_modulo_preserves_every_output_and_int32_range():
    rng = np.random.default_rng(2026120919)
    for channels in (128, 256):
        limit = channels * 126**2
        products = rng.integers(-limit, limit + 1, (4, 6, 6), dtype=np.int64)
        ops = Operations()
        actual = delay_output_modulo(products, 253, ops)
        expected = centered(A @ (products % 253) @ A.T, 253)
        np.testing.assert_array_equal(actual, expected)
        assert ops.counts["add_sub"] == 100 * 4
        assert ops.counts["shift"] == 30 * 4
    # A sign-aligned raw plane table attains the largest output's L1 bound.
    signs = np.sign(np.outer(A[3], A[3])).astype(np.int64)
    products = signs * (256 * 126**2)
    ops = Operations()
    actual = separable(products, inverse_line, ops)
    assert actual[3, 3] == 256 * 126**2 * 19**2 < 2**31
    with pytest.raises(ValueError):
        separable(signs * (512 * 126**2), inverse_line, Operations())


def test_folded_modulo_handles_signed_edges_and_keeps_each_congruence():
    rng = np.random.default_rng(2026120920)
    values = np.concatenate((np.array([-2**31, -2**31 + 1, -1, 0, 1, 2**31 - 1]),
                             rng.integers(-2**31, 2**31, 4096, dtype=np.int64)))
    for modulus in MODULI:
        actual, stages = folded_modulo(values, modulus)
        np.testing.assert_array_equal(actual, centered(values, modulus))
        for stage in stages:
            np.testing.assert_array_equal(stage % modulus, values % modulus)


def test_full_int32_fold_range_is_certified_without_random_sampling():
    for modulus in MODULI:
        lower, upper = -(2**31), 2**31 - 1
        for _ in range(8):
            lower, upper = fold_interval(lower, upper, modulus)
        assert 0 <= lower <= upper < 2 * modulus
        for start in range(-520, 521, 31):
            for length in (0, 1, 15, 127, 255, 256, 511):
                values = np.arange(start, start + length + 1)
                folded = (values & 255) + (256 - modulus) * (values >> 8)
                assert fold_interval(start, start + length, modulus) == (folded.min(), folded.max())


def test_deferring_modulo_requires_integer_inverse_not_fp32_inverse():
    products = np.zeros((6, 6), dtype=np.int64)
    products[3, 3], products[1, 1] = 2**20, 1
    expected = A @ products @ A.T
    rounded = A.astype(np.float32) @ products.astype(np.float32) @ A.T.astype(np.float32)
    assert expected[3, 3] == 2**26 + 1 and rounded[3, 3] == 2**26
    assert int(rounded[3, 3]) % 253 != expected[3, 3] % 253
    early = A.astype(np.float32) @ (products % 253).astype(np.float32) @ A.T.astype(np.float32)
    np.testing.assert_array_equal(early.astype(np.int64) % 253, expected % 253)
