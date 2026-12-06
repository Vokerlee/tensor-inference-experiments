from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from headroom_window_probe import cells, transformed
from producer_exact_winograd import tile_major
from producer_fixed_headroom import prepare, provider
from producer_grid_stripes import prepare_stripe
from producer_zero_headers import quantize
from winograd_headroom_policy import reconcile


@pytest.mark.parametrize("headroom", range(7))
def test_fixed_frontend_matches_established_window_reconciliation(headroom):
    rng = np.random.default_rng(501)
    values = (
        torch.from_numpy(rng.normal(size=(2, 257, 6, 6)).astype(np.float32))
        .bfloat16()
        .float()
    )
    grid = quantize(values).grid
    for first in (0, 256):
        actual = prepare(grid, first, headroom=headroom)
        old = prepare_stripe(grid, first)
        if headroom == 6:
            assert actual.statistics == old.statistics
            np.testing.assert_array_equal(actual.codes, old.codes)
            np.testing.assert_array_equal(actual.exponents, old.exponents)
        windows = actual.grid.windows(0, 8, tile=2, padding=0)
        e = windows.exponents.numpy()
        e = np.pad(e, ((0, 0), (0, (-e.shape[1]) % 2), (0, 0), (0, 0))).reshape(
            8, 1, 32
        )
        aligned, ref = reconcile(cells(windows.codes.numpy()), e, headroom)
        codes, exponents = transformed(aligned, ref)
        codes = tile_major(codes, 2, planes=True)
        exponents = tile_major(exponents, 2, planes=True)
        np.testing.assert_array_equal(actual.codes, codes)
        np.testing.assert_array_equal(actual.exponents, exponents)
        assert actual.statistics["reconciliation"]["headroom_bits"] == headroom


@pytest.mark.parametrize("headroom", (-1, 7, True))
def test_invalid_headroom_rejects(headroom):
    with pytest.raises(ValueError):
        provider(headroom)
