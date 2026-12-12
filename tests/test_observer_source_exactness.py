"""Hand-exact lattice boundaries and normal-range controls."""

from fractions import Fraction as F
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from native_scalar_gate import UnsupportedArithmetic
from observer_source_exactness import CTZ7, off_grid, source_radius


def test_normalized_bf16_lattice_boundaries_and_signed_zero():
    x = np.array([[1., 129 / 128, -129 / 128, 0., -0.]], dtype=np.float32)
    mask, counts, _ = off_grid(x, np.array([[1]], dtype=np.int32))
    np.testing.assert_array_equal(mask, [[False, True, True, False, False]])
    assert counts.item() == 2
    assert off_grid(x[:, :1], np.array([[7]], dtype=np.int32))[1].item() == 0
    assert off_grid(x[:, :1], np.array([[8]], dtype=np.int32))[1].item() == 1
    assert CTZ7[0] == 7 and CTZ7[1] == 0 and CTZ7[64] == 6


def test_even_rounding_translation_is_required_at_midpoints():
    x = F(1, 2)
    assert round(128 - x) == 128 - round(x)
    assert round(1 - x) != 1 - round(x)
    for sign in (-1, 1):
        value = sign * F(129, 128)
        coarse, fine = F(2), F(1, 64)
        q = round(value / coarse)
        d = round((q * coarse - value) / fine)
        assert d == 128 * q - round(value / fine)
        assert q * coarse - value - d * fine == round(value / fine) * fine - value


def test_count_bound_has_exact_positive_oracle_and_zero_branch():
    counts = np.array([[0, 1], [0, 2]], dtype=np.uint16)
    radius, blocks, work = source_radius(counts, np.zeros((2, 2), dtype=np.int32), [1., 1.])
    assert blocks[0] == 0
    assert F(float(radius)) ** 2 >= F(3, 65536)
    assert work['convert_fp32'] == 4 and work['scale'] == 2
    zero, _, _ = source_radius(np.zeros((1, 1), dtype=np.uint16), np.array([[-100]], dtype=np.int32), [1.])
    assert zero == 0


def test_subnormals_non_bf16_and_positive_underflow_are_rejected():
    for value in (1.1, 2. ** -127, np.inf, np.nan):
        with pytest.raises(UnsupportedArithmetic):
            off_grid(np.array([[value]], dtype=np.float32), np.array([[0]], dtype=np.int32))
    with pytest.raises(UnsupportedArithmetic):
        source_radius(np.ones((1, 1), dtype=np.uint16), np.array([[-100]], dtype=np.int32), [1.])
    with pytest.raises(UnsupportedArithmetic):
        source_radius(np.array([[257]], dtype=np.uint16), np.array([[0]], dtype=np.int32), [1.])


def test_partial_tiles_count_only_valid_coordinates_and_charge_the_read():
    x = np.zeros((2, 257), dtype=np.float32)
    x[:, -1] = 129 / 128
    _, counts, work = off_grid(x, np.ones((2, 2), dtype=np.int32))
    np.testing.assert_array_equal(counts, [[0, 1], [0, 1]])
    assert work['materialized_extra_bf16_read_bytes'] == 1028
    assert work['popcount_128'] == 6
