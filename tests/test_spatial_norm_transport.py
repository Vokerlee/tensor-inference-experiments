"""Spatial-norm invariants, affine bias, real edges and noncommuting controls."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_norm_transport import affine, basis, constant


@pytest.mark.parametrize("shape", ((1, 8, 8, 7), (2, 7, 9, 5), (1, 2, 3, 4)))
def test_spatial_basis_preserves_channel_norm_and_real_edges(shape):
    x = np.random.default_rng(42).normal(size=shape)
    transformed = basis(x)
    np.testing.assert_allclose(
        np.sum(x * x, axis=(1, 2)),
        np.sum(transformed * transformed, axis=(1, 2)),
        rtol=2e-15,
        atol=2e-14,
    )
    np.testing.assert_allclose(
        basis(transformed, inverse=True), x, rtol=2e-14, atol=2e-14
    )
    hh, ww = shape[1] // 4 * 4, shape[2] // 4 * 4
    np.testing.assert_array_equal(transformed[:, hh:], x[:, hh:])
    np.testing.assert_array_equal(transformed[:, :, ww:], x[:, :, ww:])


def test_channel_dependent_affine_gain_and_transformed_bias_commute():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(1, 7, 9, 5))
    g = np.sqrt(np.sum(x * x, axis=(1, 2)))
    gain = 1 + np.linspace(-2, 2, 5) * (g / (g.mean(-1, keepdims=True) + 1e-6))[0]
    bias = np.linspace(-1, 1, 5)
    np.testing.assert_allclose(
        basis(x * gain + bias), affine(basis(x), gain, bias), rtol=2e-14, atol=2e-14
    )
    wrong = basis(x) * gain + bias
    assert np.linalg.norm(wrong - basis(x * gain + bias)) > 1
    ones = constant(x.shape, dtype=np.float64)
    assert ones[0, 0, 0, 0] == 4 and ones[0, 0, 1, 0] == 0
    assert ones[0, -1, -1, 0] == 1


def test_gelu_like_nonlinearity_and_row_rms_do_not_commute_with_spatial_basis():
    x = np.random.default_rng(42).normal(size=(1, 4, 4, 7))
    relu = lambda y: np.maximum(y, 0)
    row_rms = lambda y: y / np.sqrt(np.mean(y * y, axis=-1, keepdims=True) + 1e-6)
    assert np.linalg.norm(basis(relu(x)) - relu(basis(x))) > 1
    assert np.linalg.norm(basis(row_rms(x)) - row_rms(basis(x))) > 1
