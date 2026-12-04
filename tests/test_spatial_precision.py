"""Independent spatial inverse, real-linear error budget and boundary checks."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_precision import (
    dequantize,
    haar,
    join_tiles,
    select_inverse_budget,
    split_tiles,
)


@pytest.mark.parametrize("size", (2, 4, 8))
def test_inverse_and_parseval_on_exact_dyadic_inputs(size):
    x = (
        np.random.default_rng(size)
        .integers(-1000, 1000, (3, size, size, 17))
        .astype(np.float64)
    )
    transformed = haar(x)
    np.testing.assert_array_equal(haar(transformed, inverse=True), x)
    assert np.square(transformed).sum() == np.square(x).sum()
    constant = np.ones_like(x)
    coefficient = haar(constant)
    assert np.count_nonzero(coefficient) == 3 * 17
    assert np.all(coefficient[:, 0, 0] == size)


def test_real_inverse_budget_by_independent_impulse_matrix():
    size = 4
    rng = np.random.default_rng(42)
    original = rng.normal(size=(2, size, size, 96)).astype(np.float32)
    selected = select_inverse_budget(original, tolerance_bits=2)
    fine = dequantize(haar(original), 8)
    # Construct the inverse from individual basis impulses, independent of
    # controller support indexing. Evaluate the resulting linear map in FP64.
    impulses = np.eye(size * size).reshape(size * size, size, size, 1)
    inverse = haar(impulses, inverse=True).reshape(size * size, size * size).T
    coefficient_error = (selected.values.astype(np.float64) - fine).reshape(
        2, size * size, 96
    )
    reconstructed_error = np.einsum("ij,bjc->bic", inverse, coefficient_error)
    worst = np.max(np.abs(reconstructed_error), axis=-1).reshape(2, size, size)
    assert np.all(worst <= selected.inverse_error_bound + 1e-14)
    assert np.all(
        selected.inverse_error_bound
        <= np.ldexp(selected.amplitude, -2)[:, None, None] + 1e-14
    )
    assert set(np.unique(selected.widths)) <= {0, 4, 6, 8}


def test_constant_tile_can_elide_all_details_without_changing_affine_result():
    rng = np.random.default_rng(7)
    pixel = rng.normal(size=(1, 1, 1, 384)).astype(np.float32)
    source = np.broadcast_to(pixel, (1, 8, 8, 384)).copy()
    selected = select_inverse_budget(source, tolerance_bits=12)
    assert np.count_nonzero(selected.widths) == 1
    weight = rng.integers(-7, 8, (384, 128)).astype(np.float64)
    dense = selected.values.reshape(-1, 384).astype(np.float64) @ weight
    retained = selected.widths.ravel() > 0
    sparse = np.zeros_like(dense)
    sparse[retained] = (
        selected.values.reshape(-1, 384)[retained].astype(np.float64) @ weight
    )
    np.testing.assert_array_equal(dense, sparse)


def test_interior_tiling_preserves_real_odd_edges():
    source = np.arange(7 * 9 * 3, dtype=np.float32).reshape(7, 9, 3)
    blocks, hh, ww = split_tiles(source, 4)
    assert (hh, ww) == (4, 8)
    restored = source.copy()
    restored[:hh, :ww] = join_tiles(haar(haar(blocks), inverse=True), hh, ww)
    np.testing.assert_array_equal(restored, source)
    assert 7 * 9 - blocks.shape[0] * 16 == 31
