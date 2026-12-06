from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from producer_coordinate_stream import align, coordinate_rows, prepare_headers
from producer_exact_winograd import reconcile_k
from producer_grid import GridWindows
from winograd_input_encoding import _axis
from exact_dyadic_packing import normalize_integer


def test_stream_matches_existing_full_alignment_transform_and_normalization():
    rng = np.random.default_rng(42)
    for channels, padded in ((32, 128), (128, 128), (256, 256)):
        codes = rng.integers(-127, 128, (3, padded, 4, 4), dtype=np.int8)
        codes[:, channels:] = 0
        codes[0, :, 0, 0] = 0
        exponents = rng.integers(-9, 10, (3, padded // 128, 4, 4), dtype=np.int32)
        exponents[0, :, 0, 0] = 1000  # Zero cells must not determine the common grid.
        original = codes.copy()
        header = prepare_headers(codes, exponents, channels=channels)
        aligned = reconcile_k(
            GridWindows(torch.from_numpy(codes), torch.from_numpy(exponents), 128)
        )
        np.testing.assert_array_equal(
            header.common_exponents, aligned.exponents.numpy()[:, 0]
        )
        transformed = _axis(_axis(aligned.codes, 2).transpose(-1, -2), 2).transpose(
            -1, -2
        )
        transformed = transformed.permute(2, 3, 0, 1).flatten(0, 1).contiguous().numpy()
        expected, powers, _ = normalize_integer(
            transformed, np.broadcast_to(aligned.exponents.numpy()[None], (16, 3, 1))
        )
        for i in range(4):
            for j in range(4):
                for row in coordinate_rows(codes, exponents, header, i, j):
                    actual = row.low.astype(np.int32) + 256 * row.high.astype(np.int32)
                    np.testing.assert_array_equal(
                        actual, expected[4 * i + j, row.window, :channels]
                    )
                    assert row.exponent == powers[4 * i + j, row.window, 0]
                    assert row.presence == int(np.any(row.low)) | (
                        int(np.any(row.high)) << 1
                    )
                    assert row.transform_scratch_bytes == 4 * channels
                    assert row.digit_buffer_bytes == 2 * channels
                    assert not row.low.flags.writeable and not row.high.flags.writeable
        np.testing.assert_array_equal(codes, original)
        assert header.common_exponents.nbytes == 2 * len(codes)
        assert header.source_values_examined == 16 * len(codes) * channels


def test_signed_rounding_matches_exact_integer_ties_even():
    for value in range(-127, 128):
        for shift in range(-6, 10):
            assert align(value, 0, shift) == round(value / (2.0**shift))


def test_zero_rows_views_reuse_and_bad_padding():
    codes = np.zeros((2, 128, 4, 4), np.int8)
    exponents = np.zeros((2, 1, 4, 4), np.int32)
    headers = prepare_headers(codes, exponents, channels=32)
    rows = coordinate_rows(codes, exponents, headers, 0, 0)
    first = next(rows)
    second = next(rows)
    assert np.shares_memory(first.low, second.low)
    assert second.presence == 0 and second.exponent == 0
    codes[:, 33] = 1
    with pytest.raises(ValueError):
        prepare_headers(codes, exponents, channels=32)
