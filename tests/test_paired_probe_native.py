from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paired_probe_native import ceil_sqrt, encode, gamma, ordered_projection, planes_for_bound


def test_full_signed_digits_cover_boundary_residues_and_reconstruct():
    values = np.array([-32896, -32768, -129, -128, 127, 128, 32639], dtype=np.int32)
    digits = encode(values, 2)
    np.testing.assert_array_equal(digits[0] + 256 * digits[1].astype(np.int64), values)
    assert np.any(digits == -128)
    with pytest.raises(ValueError):
        encode(np.array([32640]), 2)
    assert planes_for_bound(32639) == 2 and planes_for_bound(32640) == 3
    assert planes_for_bound(130815, 512) == 2


def test_rational_sqrt_is_rounded_to_the_conservative_side():
    for value in (Fraction(0), Fraction(1, 7), Fraction(2), gamma(176) ** 2):
        result = ceil_sqrt(value)
        assert Fraction.from_float(result) ** 2 >= value


def test_exact_candidate_integer_partials_and_separate_reconstruction():
    values = np.array([[127., -127., 3., 1.]]) * 2 ** -7
    coefficients = np.array([[127, -128, 128, -129]], dtype=np.int32)
    digits = encode(coefficients, 2)
    actual, checked = ordered_projection(values, digits, [-4], exact_partials=True)
    expected = values @ np.ldexp(coefficients.astype(float), -4).T
    np.testing.assert_array_equal(actual, expected)
    assert checked == 2


def test_underflow_contract_is_rejected_instead_of_silently_certified():
    with pytest.raises(AssertionError):
        ordered_projection(np.array([[2. ** -120]]), np.ones((1, 1, 1), dtype=np.int16), [-20])
