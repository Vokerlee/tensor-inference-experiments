"""Independent references for headroom, alignment and bounded transforms."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from producer_grid import GridWindows, quantize
from producer_grid_winograd import encode, reconcile, shift_round
from winograd_reference import transforms


def test_wide_signed_rounding_includes_ties_large_right_shifts_and_overflow():
    values = torch.tensor([-8388607, -7, -5, -3, -1, 0, 1, 3, 5, 7, 8388607],
                          dtype=torch.int32)[:, None]
    shifts = torch.arange(-6, 31, dtype=torch.int32)[None]
    expected = torch.ldexp(values.double().expand(-1, shifts.numel()), -shifts).round().long()
    torch.testing.assert_close(shift_round(values, shifts).long(), expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="exceeds signed"):
        shift_round(torch.tensor([1 << 30], dtype=torch.int32), torch.tensor([-1], dtype=torch.int32))


@pytest.mark.parametrize("tile,working_bits,headroom", [(2, 16, 6), (4, 16, 1),
                                                      (2, 24, 14), (4, 24, 9)])
def test_shared_exponent_alignment_and_transform_match_independent_int64_reference(tile, working_bits, headroom):
    generator = torch.Generator().manual_seed(337)
    extent = tile + 2
    codes = torch.randint(-127, 128, (2, 64, extent, extent), generator=generator,
                          dtype=torch.int8)
    exponents = torch.randint(-10, 11, (2, 2, extent, extent), generator=generator,
                              dtype=torch.int32)
    windows = GridWindows(codes, exponents, 32)
    aligned, working, statistics = reconcile(windows, tile=tile, working_bits=working_bits)
    assert statistics["exact_left_shift_headroom"] == headroom
    expected_aligned = torch.ldexp(codes.double(), (exponents - working[..., None, None])
                                   .repeat_interleave(32, 1)).round().long()
    torch.testing.assert_close(aligned.long(), expected_aligned, rtol=0, atol=0)
    matrix = transforms(tile, dtype=torch.float64).input.long()
    expected_wide = matrix @ expected_aligned @ matrix.t()
    assert expected_wide.abs().max() < (1 << (working_bits - 1))
    encoded = encode(windows, tile=tile, working_bits=working_bits, block=128)
    actual_wide = torch.ldexp(expected_wide.double(), working.repeat_interleave(32, 1)[..., None, None])
    actual_wide = actual_wide.permute(2, 3, 0, 1).flatten(0, 1)
    actual_wide = torch.nn.functional.pad(actual_wide, (0, 64))
    scales = torch.ldexp(torch.ones_like(encoded.exponents, dtype=torch.float64), encoded.exponents)
    expected_codes = (actual_wide.reshape(extent ** 2, 2, 1, 128) / scales[..., None]).round()
    torch.testing.assert_close(encoded.codes.long(), expected_codes.reshape(encoded.codes.shape).long(),
                               rtol=0, atol=0)


def test_alignment_is_exact_when_scale_spread_fits_headroom_and_ignores_zero_padding():
    codes = torch.ones(1, 32, 4, 4, dtype=torch.int8)
    codes[..., 0, :] = 0
    exponents = torch.full((1, 1, 4, 4), -25, dtype=torch.int32)
    exponents[..., 2:, :] = -21
    exponents[..., 0, :] = 100
    windows = GridWindows(codes, exponents, 32)
    aligned, working, statistics = reconcile(windows)
    assert working.item() == -25
    assert statistics["source_values_changed_by_alignment"] == 0
    assert statistics["maximum_source_scale_spread"] == 4
    encoded = encode(windows)
    assert torch.count_nonzero(encoded.codes[..., 32:]) == 0


@pytest.mark.parametrize("tile", [2, 4])
def test_encoded_real_grid_zero_windows(tile):
    grid = quantize(torch.zeros(1, 37, 5, 7))
    encoded = encode(grid.windows(0, 2, tile=tile), tile=tile)
    assert torch.count_nonzero(encoded.codes) == 0
    assert torch.count_nonzero(encoded.exponents) == 0
    assert torch.isfinite(encoded.reconstructed()).all()
