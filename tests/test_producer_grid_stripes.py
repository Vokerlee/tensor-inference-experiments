from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exact_dyadic_packing import normalize_integer
from producer_exact_winograd import prepare_source
from producer_grid_stripes import grid_stripe, prepare_stripe


@pytest.mark.parametrize("channels", [1, 128, 257, 512])
def test_stripes_reuse_original_cells_and_preserve_full_grid_canonical_codes(channels):
    x = (
        np.random.default_rng(channels)
        .normal(size=(2, channels, 6, 6))
        .astype(np.float32)
    )
    full = prepare_source(x)
    refs = np.broadcast_to(full.exponents[None], (16, *full.exponents.shape))
    codes, exponents, _ = normalize_integer(full.codes, refs)
    for k, start in enumerate(range(0, channels, 256)):
        view = grid_stripe(full.grid, start)
        assert (
            view.codes.untyped_storage().data_ptr()
            == full.grid.codes.untyped_storage().data_ptr()
        )
        assert (
            view.exponents.untyped_storage().data_ptr()
            == full.grid.exponents.untyped_storage().data_ptr()
        )
        integer = prepare_stripe(full.grid, start)
        floating = prepare_stripe(full.grid, start, frontend="fp32")
        np.testing.assert_array_equal(integer.codes, codes[:, :, start : start + 256])
        np.testing.assert_array_equal(integer.exponents, exponents[:, :, k : k + 1])
        # A floating transform retains the producer grid. Integer reconciliation
        # can round it when spatial exponent spread exceeds its working width.
        if not integer.statistics["reconciliation"][
            "source_values_changed_by_alignment"
        ]:
            np.testing.assert_array_equal(floating.codes, integer.codes)
            np.testing.assert_array_equal(floating.exponents, integer.exponents)
        torch.testing.assert_close(
            view.reconstructed(),
            full.grid.reconstructed()[:, start : start + 256],
            rtol=0,
            atol=0,
        )


def test_stripe_alignment_and_frontend_contract_are_explicit():
    grid = prepare_source(np.zeros((1, 257, 6, 6), np.float32)).grid
    for start in (-256, 1, 512):
        with pytest.raises(ValueError):
            grid_stripe(grid, start)
    with pytest.raises(ValueError):
        prepare_stripe(grid, 0, frontend="bf16")


def test_sparse_channel_tail_can_violate_integer_float_equivalence():
    values = np.random.default_rng(1).normal(size=(2, 1, 6, 6)).astype(np.float32)
    grid = prepare_source(values).grid
    integer = prepare_stripe(grid, 0)
    floating = prepare_stripe(grid, 0, frontend="fp32")
    assert (
        integer.statistics["reconciliation"]["source_values_changed_by_alignment"] > 0
    )
    actual = np.ldexp(integer.codes.astype(np.float32), integer.exponents[..., 0, None])
    expected = np.ldexp(
        floating.codes.astype(np.float32), floating.exponents[..., 0, None]
    )
    assert not np.array_equal(actual, expected)
