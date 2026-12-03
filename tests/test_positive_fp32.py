"""Exact rational checks of directed bounds, including unsupported domains."""

from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from positive_fp32 import Upper, downward_budget


def test_upward_products_and_sums_enclose_exact_rational_results():
    rng = np.random.default_rng(8157)
    a = np.ldexp(rng.uniform(1, 2, 500).astype(np.float32), rng.integers(-60, 61, 500))
    b = np.ldexp(rng.uniform(1, 2, 500).astype(np.float32), rng.integers(-60, 61, 500))
    for result, operation in [
        (Upper.exact(a).add(Upper.exact(b)), lambda x, y: x + y),
        (Upper.exact(a).multiply(Upper.exact(b)), lambda x, y: x * y),
    ]:
        for i in np.flatnonzero(result.valid):
            assert Fraction(float(result.value[i])) >= operation(
                Fraction(float(a[i])), Fraction(float(b[i]))
            )


def test_positive_reduction_and_static_conversion_remain_upper_bounds():
    data = np.array([[0, 1.1, 2**-40], [1e9, 0, 1]], dtype=np.float64)
    bound = Upper.metadata(data).sum(axis=1)
    for row in range(2):
        assert Fraction(float(bound.value[row])) >= sum(
            Fraction(float(x)) for x in data[row]
        )
    assert bound.valid.all()


def test_exact_zeros_do_not_create_spurious_noise_and_bad_domains_are_flagged():
    zero = Upper.exact(np.zeros(4, dtype=np.float32))
    normal = Upper.exact(np.ones(4, dtype=np.float32))
    assert not zero.multiply(normal).value.any()
    assert not zero.add(zero).value.any()
    a = Upper.exact(
        np.array([1e-30, np.finfo(np.float32).max, np.nan, -1], dtype=np.float32)
    )
    b = Upper.exact(np.array([1e-20, 2, 1, 1], dtype=np.float32))
    result = a.multiply(b)
    assert not result.valid.any() and not result.value.any()


def test_downward_budget_never_exceeds_exact_positive_product():
    values = np.array([0, 2**-80, 1, 1e20], dtype=np.float32)
    for tolerance in (0, 0.01, 0.05, 0.1, 1):
        result, valid = downward_budget(tolerance, values)
        for i in np.flatnonzero(valid):
            assert Fraction(float(result[i])) <= Fraction(
                float(tolerance)
            ) ** 2 * Fraction(float(values[i]))


def test_implicit_non_fp32_inputs_cannot_hide_a_downward_conversion():
    with pytest.raises(ValueError):
        Upper.exact(np.array([0.1], dtype=np.float64))


def test_unrepresentable_tolerance_square_cannot_overflow_into_acceptance():
    value, valid = downward_budget(1e300, np.ones(2, dtype=np.float32))
    assert not valid.any() and not value.any()
