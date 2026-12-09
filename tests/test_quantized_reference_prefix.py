"""Finite-reference, quantizer-boundary and fresh-sign certificate checks."""

from itertools import product

import numpy as np
import pytest

from quantized_reference_prefix import quantize, reference, verify


@pytest.mark.parametrize("bits", [4, 8])
def test_pot_scale_thresholds_use_exact_comparisons(bits):
    bound = 2 ** (bits - 1) - 1
    for exponent in range(-60, 50):
        value = np.float32(np.ldexp(float(bound), exponent))
        below = np.nextafter(value, np.float32(0))
        above = np.nextafter(value, np.float32(np.inf))
        _, actual = quantize(np.array([[below], [value], [above]], dtype=np.float32), bits)
        np.testing.assert_array_equal(actual, [exponent, exponent, exponent + 1])


def test_sign_projection_infinity_bound_has_at_most_half_misses():
    signs = np.array(list(product((-1, 1), repeat=4)))
    for values in product(range(-2, 3), repeat=4):
        vector = np.array(values)
        for prefix in range(5):
            residual = vector.copy()
            residual[:prefix] = 0
            assert (np.abs(signs @ residual) < np.max(np.abs(residual))).sum() <= len(signs) // 2


@pytest.mark.parametrize("scale_flip", [False, True])
def test_zero_algebraic_residual_needs_finite_reference_allowance(scale_flip):
    a = np.zeros((4, 128), dtype=np.float32)
    b = np.zeros((128, 8), dtype=np.float32)
    a[:, :4] = [32768, 32, 32768, 32]
    b[:4] = np.array([32768, 1, -32768, 1], dtype=np.float32)[:, None]
    if not scale_flip:
        b[:4, 0] = [0, 127 / 32, 0, 0]
    candidate = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)
    target = reference(a, b)
    assert np.abs(candidate - target).max() == 32
    for bits in (4, 8):
        expected_q, expected_e = quantize(target, bits)
        original_q, original_e = quantize(candidate, bits)
        assert np.any(original_e != expected_e) if scale_flip else np.any(original_q != expected_q)
        for method in ("source-bound", "sketch"):
            actual, statistics = verify(a, b, candidate, bits, method=method, seed=19,
                                        a_fractional=0, b_fractional=5)
            np.testing.assert_array_equal(actual["codes"], expected_q)
            np.testing.assert_array_equal(actual["exponents"], expected_e)
            assert statistics["fallback_rows"] == 4


def test_partial_reference_queries_and_contract_rejection():
    rng = np.random.default_rng(2026120912)
    a = np.ldexp(rng.integers(-127, 128, (8, 128)).astype(np.float32), rng.integers(-4, 5, (8, 128)))
    b = np.ldexp(rng.integers(-127, 128, (128, 32)).astype(np.float32), rng.integers(-4, 5, (128, 32)))
    candidate = a @ b
    target = reference(a, b)
    for bits in (4, 8):
        expected_q, expected_e = quantize(target, bits)
        actual, statistics = verify(a, b, candidate, bits, method="sketch", seed=20)
        np.testing.assert_array_equal(actual["codes"], expected_q)
        np.testing.assert_array_equal(actual["exponents"], expected_e)
        assert statistics["reference_entries"] < candidate.size
    with pytest.raises(ValueError):
        verify(a, b, candidate.astype(np.float64), 8, method="sketch", seed=20)
    with pytest.raises(ValueError):
        verify(a, b, candidate, 8, method="sketch", seed=20, a_fractional=31)


def test_zero_input_terminates_with_defined_zero_scale():
    a = np.zeros((2, 128), dtype=np.float32)
    b = np.ones((128, 8), dtype=np.float32)
    actual, _ = verify(a, b, a @ b, 8, method="sketch", seed=21)
    np.testing.assert_array_equal(actual["codes"], 0)
    np.testing.assert_array_equal(actual["exponents"], 0)
