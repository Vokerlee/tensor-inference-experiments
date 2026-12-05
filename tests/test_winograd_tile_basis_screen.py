"""Independent matrix transforms, commuting inverses and omission witnesses."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from winograd_tile_basis_screen import f2_sources, haar_tiles, screen


def test_f2_sources_are_four_adjacent_windows_not_arbitrary_sampled_tiles():
    x = np.arange(2 * 3 * 6 * 6).reshape(2, 3, 6, 6)
    b = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]])
    actual = f2_sources(x)
    for t, (y, z) in enumerate([(0, 0), (0, 2), (2, 0), (2, 2)]):
        expected = b @ x[..., y : y + 4, z : z + 4] @ b.T
        np.testing.assert_array_equal(
            actual[:, t], expected.reshape(2, 3, 16).transpose(0, 2, 1)
        )


def test_haar_is_orthogonal_and_shared_mask_allows_commuting_output_inverses():
    rng = np.random.default_rng(411)
    x = rng.normal(size=(2, 4, 16, 5))
    h = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]) / 2
    a = np.array([[1, 1, 1, 0], [0, 1, -1, -1]])
    inverse = np.kron(a, a)
    mask = np.array([1, 0, 1, 0])
    basis = haar_tiles(x) * mask[None, :, None, None]
    first_haar = haar_tiles(basis)
    before = np.einsum("op,rtpc->rtoc", inverse, first_haar)
    after_winograd = np.einsum("op,rtpc->rtoc", inverse, basis)
    after = np.einsum("st,rtoc->rsoc", h, after_winograd)
    np.testing.assert_allclose(before, after, rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(haar_tiles(haar_tiles(x)), x, rtol=2e-14, atol=2e-14)


def test_constant_source_has_zero_detail_and_correct_inverse_work_ledger():
    rows, arrays = screen(np.ones((2, 384, 6, 6)), [4, 10])
    for row in rows:
        assert row["squared_source_error"] == 0
        assert row["retained_tile_rows_histogram"] == [0, 2, 0, 0, 0]
        assert row["inverse_after_shared_mask_n128_vector_additions"] == 2 * 56
        assert row["baseline_inverse_n128_vector_additions"] == 2 * 96
    assert arrays["active_k_groups"].shape == (2, 4, 16, 2)


def test_selected_subset_really_meets_its_declared_source_budget():
    rng = np.random.default_rng(412)
    x = rng.normal(size=(3, 272, 6, 6))
    rows, arrays = screen(x, [4, 8])
    for index, row in enumerate(rows):
        masks = arrays["masks"][arrays["selected_mask"][:, index]]
        dropped = haar_tiles(f2_sources(x)) * masks[:, :, None, None]
        actual = np.square(dropped).sum((1, 2, 3))
        np.testing.assert_allclose(actual, (arrays["row_energy"] * masks).sum(1))
        assert np.all(
            actual <= np.ldexp(arrays["row_energy"].sum(1), -row["tolerance_bits"])
        )
    with pytest.raises(ValueError):
        f2_sources(np.zeros((1, 4, 4, 4)))
