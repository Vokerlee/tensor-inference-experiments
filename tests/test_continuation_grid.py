"""Producer cells preserve raw quantization through overlapping im2col windows."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from continuation_codec import quantize
from continuation_codec import encode as encode_cells
from continuation_grid import encode
from temporal_source_screen import encode_source


def test_unpadded_single_frame_encoding_keeps_the_same_whole_cell_contract():
    source = torch.arange(96, dtype=torch.float32).reshape(1, 48, 1, 1, 2).bfloat16()
    grid = encode(source, maximum_group=128, pixel_batch=2)
    expected = encode_cells(source.permute(0, 2, 3, 4, 1).reshape(2, 48), group=16)
    assert torch.equal(grid.codes, expected.codes)
    assert torch.equal(grid.continuation, expected.continuation)
    with pytest.raises(ValueError, match='spatial positions'):
        grid.windows(torch.zeros(1, dtype=torch.int64), first_frame=0, frames=1)


def raw_windows(source, positions, first, frames):
    _, _, _, height, width = source.shape
    result = []
    for time in range(first, first + frames):
        rows = []
        for position in positions.tolist():
            image, spatial = divmod(position, (height - 2) * (width - 2))
            top, left = divmod(spatial, width - 2)
            rows.append(source[image, :, time, top:top + 3, left:left + 3].permute(1, 2, 0).reshape(-1))
        result.append(torch.stack(rows))
    return torch.stack(result)


@pytest.mark.parametrize("channels", [48, 96, 256])
@pytest.mark.parametrize("first", [0, 2])
@pytest.mark.parametrize("maximum_group", [32, 256])
def test_whole_pixel_cells_match_late_rounding_on_multiple_images_and_overlapping_windows(channels, first, maximum_group):
    generator = torch.Generator().manual_seed(1621)
    source = torch.randn(2, channels, 6, 5, 6, generator=generator).bfloat16()
    source[1, -1, 5, -1, -1] = 10000
    grid = encode(source, pixel_batch=14, maximum_group=maximum_group)
    positions = torch.tensor([0, 7, 12, 23], dtype=torch.int64)
    cells = grid.windows(positions, first_frame=first, frames=4)
    values = raw_windows(source, positions, first, 4)
    for bits in (6, 7, 8):
        actual = quantize(cells, bits)
        expected = encode_source(values, bits)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    stats = grid.statistics()
    assert stats["producer_observed_cells"] == source.numel() // grid.group
    expected_ratio = .609375 if grid.group == 16 else .5654296875 if grid.group == 256 else .5859375
    assert stats["producer_payload_bytes"] / stats["producer_bf16_bytes_equivalent"] == expected_ratio
    # A second reader reuses the already encoded source; observer counts do
    # not increase with spatial/temporal overlap or receiver bitwidth.
    grid.windows(positions.flip(0), first_frame=first, frames=4)
    assert grid.statistics() == stats


def test_native_three_frame_tail_and_plain_cell_control():
    source = torch.ones(1, 48, 3, 3, 3, dtype=torch.bfloat16)
    position = torch.zeros(1, dtype=torch.int64)
    grid = encode(source, pixel_batch=4, with_continuation=False)
    cells = grid.windows(position, first_frame=0, frames=3)
    assert cells.continuation is None
    actual, exponent = quantize(cells, 8)
    values = raw_windows(source, position, 0, 3)
    values = torch.cat((values, torch.zeros_like(values[:1])))
    expected, expected_exponent = encode_source(values, 8)
    torch.testing.assert_close(actual, expected[:3], rtol=0, atol=0)
    torch.testing.assert_close(exponent, expected_exponent[:3], rtol=0, atol=0)
    with pytest.raises(ValueError, match="spatial positions"):
        grid.windows(torch.ones(1, dtype=torch.int64), first_frame=0, frames=3)


def test_k_sized_plain_source_is_exact_at_int8_but_not_for_all_future_precisions():
    source = torch.ones(1, 256, 4, 3, 3, dtype=torch.bfloat16)
    source[:, 0], source[:, -1] = 1.25, 126
    positions = torch.zeros(1, dtype=torch.int64)
    plain = encode(source, maximum_group=256, with_continuation=False)
    precise = encode(source, maximum_group=256)
    raw = raw_windows(source, positions, 0, 4)
    plain8 = quantize(plain.windows(positions, first_frame=0, frames=4), 8)
    raw8 = encode_source(raw, 8)
    for a, b in zip(plain8, raw8):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    raw7 = encode_source(raw, 7)[0]
    plain7 = quantize(plain.windows(positions, first_frame=0, frames=4), 7)[0]
    precise7 = quantize(precise.windows(positions, first_frame=0, frames=4), 7)[0]
    assert not torch.equal(plain7, raw7)
    torch.testing.assert_close(precise7, raw7, rtol=0, atol=0)
