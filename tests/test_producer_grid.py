"""Disjoint-cell scaling and overlap reuse checked against independent references."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from producer_grid import quantize
from winograd_reference import input_tiles


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("spatial", [2, 4, 8])
def test_grid_matches_independent_cell_quantizer_including_spatial_channel_tails(bits, spatial):
    values = torch.randn(2, 37, 5, 7, generator=torch.Generator().manual_seed(317))
    grid = quantize(values, spatial=spatial, bits=bits)
    expected = torch.zeros_like(values)
    limit = (1 << (bits - 1)) - 1
    for n in range(2):
        for c in range(0, 37, 32):
            for y in range(0, 5, spatial):
                for x in range(0, 7, spatial):
                    cell = values[n, c:c + 32, y:y + spatial, x:x + spatial].double()
                    scale = 2.0 ** torch.ceil(torch.log2(cell.abs().max() / limit)).item()
                    expected[n, c:c + 32, y:y + spatial, x:x + spatial] = (cell / scale).round() * scale
    torch.testing.assert_close(grid.reconstructed(), expected, rtol=0, atol=0)
    stats = grid.statistics()
    assert stats["source_unique_payload_bytes"] == (values.numel() * bits + 7) // 8
    assert stats["source_padded_payload_bytes"] > stats["source_unique_payload_bytes"]


@pytest.mark.parametrize("tile", [2, 4])
def test_gathered_code_windows_reconstruct_same_source_pixels_as_float_reference(tile):
    values = torch.randn(2, 37, 5, 7, generator=torch.Generator().manual_seed(331))
    grid = quantize(values, spatial=2)
    expected, _ = input_tiles(grid.reconstructed(), tile)
    gathered = [grid.windows(i, min(i + 3, len(expected)), tile=tile).reconstructed()
                for i in range(0, len(expected), 3)]
    actual = torch.cat(gathered)
    torch.testing.assert_close(actual[:, :37], expected.float(), rtol=0, atol=0)
    assert torch.count_nonzero(actual[:, 37:]) == 0


def test_overlapping_windows_reuse_identical_codes_and_exponents():
    values = torch.arange(6 * 6).reshape(1, 1, 6, 6).float()
    grid = quantize(values, spatial=2)
    a, b = grid.windows(0, 1, padding=0), grid.windows(1, 2, padding=0)
    torch.testing.assert_close(a.codes[..., 2:], b.codes[..., :2], rtol=0, atol=0)
    torch.testing.assert_close(a.exponents[..., 2:], b.exponents[..., :2], rtol=0, atol=0)


def test_zero_padding_does_not_copy_clamped_boundary_values():
    grid = quantize(torch.ones(1, 1, 1, 1))
    window = grid.windows(0, 1)
    assert window.reconstructed().sum() == 1
    assert torch.count_nonzero(window.codes) == 1
    with pytest.raises(ValueError):
        grid.windows(0, 2)
    with pytest.raises(ValueError):
        quantize(torch.full((1, 1, 1, 1), float("inf")))


@pytest.mark.parametrize("spatial,origin", [(2, -1), (4, -1), (4, -3), (8, -7)])
def test_shifted_cells_match_independent_original_coordinate_quantization(spatial, origin):
    values = torch.randn(1, 37, 5, 7, generator=torch.Generator().manual_seed(751))
    grid = quantize(values, spatial=spatial, origin=origin)
    expected = torch.empty_like(values)
    for c in range(0, 37, 32):
        for y in range(origin, 5, spatial):
            for x in range(origin, 7, spatial):
                region = (slice(None), slice(c, c + 32),
                          slice(max(0, y), min(5, y + spatial)),
                          slice(max(0, x), min(7, x + spatial)))
                cell = values[region].double()
                scale = 2.**torch.ceil(torch.log2(cell.abs().max() / 127)).item()
                expected[region] = (cell / scale).round() * scale
    torch.testing.assert_close(grid.reconstructed(), expected, rtol=0, atol=0)
    for tile in (2, 4):
        windows, _ = input_tiles(expected, tile)
        actual = grid.windows(0, len(windows), tile=tile).reconstructed()
        torch.testing.assert_close(actual[:, :37], windows, rtol=0, atol=0)
        assert torch.count_nonzero(actual[:, 37:]) == 0
    assert grid.statistics()["source_grid_origin"] == origin


def test_shifted_cell_geometry_matches_stored_metadata():
    from producer_grid_geometry import geometry

    grid = quantize(torch.ones(1, 32, 32, 32), spatial=2, origin=-1)
    ledger = geometry(32, 32, 32, origin=-1)
    assert grid.exponents.numel() == ledger["stored_scale_records"]
    assert grid.codes.numel() == ledger["padded_cell_values"]
    with pytest.raises(ValueError):
        quantize(torch.ones(1, 32, 2, 2), spatial=2, origin=-2)
