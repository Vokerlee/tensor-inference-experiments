"""Independent replay against a literal dyadic matrix and scalar code moments."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_grn_replay import moments, spatial


def matrix():
    first = np.zeros((16, 16))
    signs = (
        np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]) * 0.5
    )
    for y in range(2):
        for x in range(2):
            inputs = [
                8 * y + 2 * x,
                8 * y + 2 * x + 1,
                8 * y + 2 * x + 4,
                8 * y + 2 * x + 5,
            ]
            outputs = [4 * y + x, 4 * y + x + 2, 4 * y + x + 8, 4 * y + x + 10]
            first[np.ix_(outputs, inputs)] = signs
    second = np.eye(16)
    second[np.ix_([0, 1, 4, 5], [0, 1, 4, 5])] = signs
    return second @ first


def test_replay_matches_literal_orthogonal_matrix_and_keeps_real_edges():
    x = np.random.default_rng(42).normal(size=(1, 7, 9, 3))
    expected = x.copy()
    u = matrix()
    np.testing.assert_array_equal(u @ u.T, np.eye(16))
    for y in range(0, 4, 4):
        for z in range(0, 8, 4):
            expected[0, y : y + 4, z : z + 4] = (
                u @ x[0, y : y + 4, z : z + 4].reshape(16, 3)
            ).reshape(4, 4, 3)
    np.testing.assert_allclose(spatial(x), expected, rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(
        spatial(spatial(x), inverse=True), x, rtol=2e-14, atol=2e-14
    )


@pytest.mark.parametrize("value,e4,e6", [(127, 225, 9), (-127, 1, 1)])
def test_source_moments_match_literal_clipped_codes_including_virtual_tail(
    value, e4, e6
):
    _, code, exponents, errors, lower, units = moments(
        np.full((1, 4, 4, 257), value, np.float32)
    )
    assert lower.item() == 16 * 257 * 127**2
    np.testing.assert_array_equal(
        errors[0], np.tile([257 * 127**2, 257 * e4, 257 * e6, 0], (16, 1))
    )
    assert units.item() == 0 and not exponents.any()
    assert not code[:, :, 1, 1:].any()
