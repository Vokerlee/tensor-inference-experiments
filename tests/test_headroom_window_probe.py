from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exact_dyadic_packing import normalize_integer
from headroom_window_probe import (
    digit_statistics,
    single_window_quantization,
    source,
    transformed,
)
from producer_exact_winograd import prepare_source, tile_major
from winograd_headroom_policy import reconcile


def test_source_window_order_padding_and_h6_match_frozen_reference():
    rng = np.random.default_rng(16)
    patches = (
        torch.from_numpy(rng.normal(size=(2, 384, 6, 6)).astype(np.float32))
        .to(torch.bfloat16)
        .float()
        .numpy()
    )
    grid, original, codes, metadata, stat = source(patches)
    packets, energy, residual, e = metadata
    assert packets.shape == energy.shape == residual.shape == e.shape == (8, 2, 32)
    np.testing.assert_array_equal(original[0, 0, 0], patches[0, :128, 0, 0])
    np.testing.assert_array_equal(original[1, 0, 0], patches[0, :128, 0, 2])
    aligned, reference = reconcile(codes, e, 6)
    q, exponent = transformed(aligned, reference)
    old = prepare_source(patches)
    old_exponent = np.broadcast_to(
        old.exponents[None], (16, *old.exponents.shape)
    ).copy()
    expected, expected_e, _ = normalize_integer(old.codes, old_exponent)
    np.testing.assert_array_equal(tile_major(q, 2, planes=True), expected)
    np.testing.assert_array_equal(tile_major(exponent, 2, planes=True), expected_e)
    assert stat.packets.nbytes == 2 * grid.exponents.numel()


def test_digit_statistics_counts_signed_full_range_and_zero_rows():
    codes = np.zeros((16, 2, 256), np.int32)
    codes[0, 0, :3] = [-128, 128, 257]
    counts = digit_statistics(codes)
    assert counts["digit_vectors"].tolist() == [[2], [0]]
    assert counts["high_nonzeros"][0, 0, 0] == 2
    assert counts["zero_coordinate_rows"].tolist() == [[15], [16]]


def test_single_quantization_is_not_the_same_as_double_rounding():
    values = np.zeros((1, 1, 32, 128), np.float32)
    values[0, 0, 0, 0] = 127
    values[0, 0, 1, :2] = [1.5078125, 0.5078125]
    single, e = single_window_quantization(values)
    # A quiet pixel first uses a finer scale; its intermediate 0.5078125
    # rounds to 0.5, which then rounds to zero on the window-wide scale.
    assert e[0, 0] == 0 and single[0, 0, 1, 1] == 1
