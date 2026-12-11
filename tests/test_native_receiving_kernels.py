from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from native_receiving_kernels import (high_product, low_product, source_codes,
    reconstructed_source, receiving_radius, observation_radius, weight_norms)
from native_scalar_gate import ScalarModel, UnsupportedArithmetic


def test_native_kernels_preserve_exact_integer_example_across_partial_tiles():
    x = np.tile(np.array([1., -2., 3., 0.], dtype=np.float32), (3, 73))
    w = np.tile(np.array([4., 1., -2., 3.], dtype=np.float32), (5, 73))
    expected = x.astype(np.int64) @ w.astype(np.int64).T
    np.testing.assert_array_equal(high_product(x, w), expected)
    codes, exponents = source_codes(x)
    q = reconstructed_source(codes, exponents)
    np.testing.assert_array_equal(q, x)
    actual = low_product(codes, exponents, w.astype(np.int32), [0, 0])
    np.testing.assert_array_equal(actual, expected)
    rho, _ = receiving_radius(x, q, w.astype(np.int32), [0, 0], ScalarModel())
    assert rho > 0


def test_low_int32_product_includes_negative_codes_without_clipping():
    a = np.full((2, 256), 127, dtype=np.int32)
    b = np.full((3, 256), -127, dtype=np.int32)
    result = low_product(a, np.zeros((2, 1), dtype=np.int32), b, [0])
    np.testing.assert_array_equal(result, -256 * 127 ** 2)


def test_invalid_bf16_or_scaled_subnormal_is_unsupported():
    with pytest.raises(UnsupportedArithmetic):
        high_product(np.array([[1.1]], dtype=np.float32), np.ones((1, 1), dtype=np.float32))
    with pytest.raises(UnsupportedArithmetic):
        low_product(np.ones((1, 1), dtype=np.int32), np.array([[-127]]),
                    np.ones((1, 1), dtype=np.int32), [0])


def test_native_observation_radius_covers_exact_uniform_entry_allowance():
    exponents = np.array([[-6, -5], [-8, -7]], dtype=np.int32)
    wexp = [-9, -10]
    magnitudes = [1000, 1200]
    radius, rows = observation_radius(exponents, wexp, magnitudes, 300, ScalarModel())
    gamma = Fraction(134, 2 ** 24 - 134)
    truth = 0
    for row in range(2):
        bound = sum(Fraction(min(256, 300 - 256 * g) * magnitudes[g]) *
                    Fraction(2) ** (int(exponents[row, g]) - 1 + wexp[g]) for g in range(2))
        assert Fraction(float(rows[row])) >= gamma * bound
        truth += (gamma * bound) ** 2 * 63
    assert Fraction(float(radius)) ** 2 >= truth


def test_offline_weight_norms_accept_numpy_exponents_without_bounded_fraction_internals():
    codes = np.full((3, 300), 127, dtype=np.int32)
    array_exponents = np.array([2, -2], dtype=np.int32)
    actual = weight_norms(codes, array_exponents, 256)
    np.testing.assert_array_equal(actual, weight_norms(codes, [2, -2], 256))
    for i, count in enumerate((256, 44)):
        truth = Fraction(3 * count * 127 ** 2) * Fraction(2) ** (2 * int(array_exponents[i]))
        assert Fraction(float(actual[i])) ** 2 >= truth
