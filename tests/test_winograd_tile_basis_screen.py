"""Independent matrix transforms, commuting inverses and omission witnesses."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from winograd_tile_basis_screen import (
    f2_sources,
    haar_tiles,
    output_tile_energy,
    screen,
)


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


def test_saved_output_detail_energy_equals_executed_shared_mask_error_with_bias():
    rng = np.random.default_rng(413)
    x = rng.integers(-4, 5, size=(2, 3, 6, 6)).astype(np.float64)
    w = rng.integers(-4, 5, size=(5, 3, 3, 3)).astype(np.float64)
    bias = np.arange(5) * 128
    reference = np.empty((2, 5, 4, 4))
    for y in range(4):
        for z in range(4):
            reference[:, :, y, z] = (
                np.einsum("rcij,ncij->rn", x[..., y : y + 3, z : z + 3], w) + bias
            )
    g = np.array([[1, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0, 0, 1]])
    transformed_w = (g @ w @ g.T).reshape(5, 3, 16).transpose(2, 1, 0)
    a = np.array([[1, 1, 1, 0], [0, 1, -1, -1]])
    inverse = np.kron(a, a)
    source = haar_tiles(f2_sources(x))
    energies = output_tile_energy(reference)
    no_bias_energies = output_tile_energy(reference - bias[None, :, None, None])
    np.testing.assert_array_equal(energies[:, 1:], no_bias_energies[:, 1:])
    for mode in range(8):
        dropped = np.array([False, *[bool(mode & (1 << k)) for k in range(3)]])
        products = np.einsum(
            "rtpc,pcn->rtpn", source * ~dropped[None, :, None, None], transformed_w
        )
        tiles = haar_tiles(np.einsum("op,rtpn->rton", inverse, products))
        actual = np.empty_like(reference)
        for t, (y, z) in enumerate([(0, 0), (0, 2), (2, 0), (2, 2)]):
            actual[:, :, y : y + 2, z : z + 2] = (
                tiles[:, t].transpose(0, 2, 1).reshape(2, 5, 2, 2)
                + bias[None, :, None, None]
            )
        np.testing.assert_array_equal(
            np.square(actual - reference).sum((1, 2, 3)), (energies * dropped).sum(1)
        )
    rows, _ = screen(x, [4, 8, 16], reference)
    for row in rows:
        if row["decision_domain"] == "output_oracle":
            assert row["squared_receiver_error"] <= np.ldexp(
                row["receiver_energy"], -row["tolerance_bits"]
            )
