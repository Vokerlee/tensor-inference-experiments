from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from producer_grid import quantize


@pytest.mark.parametrize("group", [32, 128, 256])
def test_pixel_cells_match_independent_channel_reductions_with_tails(group):
    values = torch.randn(2, 257, 2, 3, generator=torch.Generator().manual_seed(7))
    values[0, :group, 0, 0] = 0
    grid = quantize(values, spatial=1, group=group)
    expected = torch.empty_like(values)
    for batch in range(2):
        for first in range(0, 257, group):
            for y in range(2):
                for x in range(3):
                    cell = values[batch, first : first + group, y, x].double()
                    maximum = cell.abs().max()
                    scale = (
                        2.0 ** torch.ceil(torch.log2(maximum / 127)).item()
                        if maximum
                        else 1
                    )
                    expected[batch, first : first + group, y, x] = (
                        cell / scale
                    ).round() * scale
    torch.testing.assert_close(grid.reconstructed(), expected, rtol=0, atol=0)
    assert grid.exponents.shape == (2, (257 + group - 1) // group, 2, 3)
    assert torch.count_nonzero(grid.codes[:, 257:]) == 0


def test_other_pixels_and_channel_groups_do_not_change_cell_codes_or_scales():
    values = torch.ones(1, 256, 6, 6)
    before = quantize(values, spatial=1, group=128)
    values[0, 5, 2, 3] = 1024
    after = quantize(values, spatial=1, group=128)
    mask = torch.ones_like(before.codes, dtype=torch.bool)
    mask[:, :128, 2, 3] = False
    torch.testing.assert_close(before.codes[mask], after.codes[mask], rtol=0, atol=0)
    assert (before.exponents != after.exponents).sum() == 1
    a, b = after.windows(0, 1, padding=0), after.windows(1, 2, padding=0)
    torch.testing.assert_close(a.codes[..., 2:], b.codes[..., :2], rtol=0, atol=0)
    torch.testing.assert_close(
        a.exponents[..., 2:], b.exponents[..., :2], rtol=0, atol=0
    )


def test_single_pixel_origin_contract_remains_explicit():
    with pytest.raises(ValueError):
        quantize(torch.ones(1, 32, 2, 2), spatial=1, origin=-1)
