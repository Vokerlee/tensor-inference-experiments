from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exact_residual_probe import bit_words, direct_squared_allowances, residual_format


@pytest.mark.parametrize("exponent", [-20, 0, 20])
def test_exhaustive_finite_bf16_values_on_an_unclipped_fixed_grid(exponent):
    words = np.arange(65536, dtype=np.uint32)
    words = words[(words & 0x7f80) != 0x7f80]
    values = (words << 16).view(np.float32).astype(float)
    step = 2. ** exponent
    values = values[np.isfinite(values) & (np.abs(values) <= 127 * step)]
    q = np.rint(values / step) * step
    d, exact, low = residual_format(values, q)
    assert exact.all() and not np.any(low)
    assert np.all(np.abs(d) <= step / 2)


def test_stochastic_rounding_does_not_inherit_the_nearest_exactness_property():
    # A finite-P256 upward coin can select 1 for x=3/512 on a unit grid.
    d, exact, _ = residual_format(np.array([[3 / 512]]), np.array([[1.]]))
    assert not exact[0, 0] and d[0, 0] == 509 / 512


def test_lost_fp64_tail_cannot_create_a_false_exactness_claim():
    d, exact, low = residual_format(np.array([[2. ** -100]]), np.array([[1.]]))
    assert d[0, 0] == 1. and low[0, 0] == -2. ** -100
    assert not exact[0, 0]


def test_bit_pattern_comparison_distinguishes_signed_zero():
    assert bit_words(np.array([0.], dtype=np.float32))[0] != bit_words(np.array([-0.], dtype=np.float32))[0]


def test_zero_residual_has_zero_direct_allowance():
    values = direct_squared_allowances(np.zeros((2, 1)), np.ones((1, 3, 5), dtype=np.int16), [0], 1, 3)
    assert values == [Fraction(0)]
