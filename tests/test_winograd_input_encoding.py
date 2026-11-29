"""Independent matrix, signed-rounding and direct-convolution contracts."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from integer_winograd import prepare
from winograd_input_encoding import convolution, encode, integer_transform, round_shift, scale_exponents
from winograd_reference import (input_tiles, inverse_outputs, restore_tiles, transform_inputs,
                                 transform_weights, transforms)


@pytest.mark.parametrize("tile", [2, 4])
def test_integer_shift_add_transform_matches_independent_int64_matrix_product(tile):
    generator = torch.Generator().manual_seed(301)
    codes = torch.randint(-127, 128, (3, 7, tile + 2, tile + 2), generator=generator,
                          dtype=torch.int8)
    scheme = transforms(tile, dtype=torch.float64)
    matrix = scheme.input.long()
    expected = matrix @ codes.long() @ matrix.t()
    expected = expected.permute(2, 3, 0, 1).flatten(0, 1)
    torch.testing.assert_close(integer_transform(codes, tile).long(), expected, rtol=0, atol=0)


def test_signed_shift_rounding_covers_both_signs_ties_and_left_shifts():
    values = torch.arange(-12700, 12701, dtype=torch.int32)[:, None]
    shifts = torch.arange(-6, 12, dtype=torch.int32)[None]
    expected = torch.ldexp(values.double().expand(-1, shifts.numel()), -shifts).round().long()
    torch.testing.assert_close(round_shift(values, shifts).long(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("bits", [4, 8])
def test_scale_boundaries_and_adjacent_values_select_smallest_covering_power(bits):
    limit = (1 << (bits - 1)) - 1
    boundary = torch.tensor(float(limit))
    maxima = torch.stack((torch.tensor(0.), torch.nextafter(boundary, torch.tensor(0.)),
                          boundary, torch.nextafter(boundary, torch.tensor(float("inf")))))
    exponents = scale_exponents(maxima, bits)
    assert exponents.tolist() == [0, 0, 0, 1]
    nonzero = maxima[1:]
    torch.testing.assert_close(exponents[1:].double(),
                               (nonzero.double() / limit).log2().ceil(), rtol=0, atol=0)


@pytest.mark.parametrize("tile", [2, 4])
def test_integer_input_encoding_preserves_source_grid_and_k_tail(tile):
    generator = torch.Generator().manual_seed(303)
    tiles = torch.randint(-3, 4, (3, 37, tile + 2, tile + 2), generator=generator).float()
    encoded = encode(tiles, tile=tile, block=128)
    scheme = transforms(tile, dtype=torch.float64)
    expected = transform_inputs(tiles.double(), scheme)
    # Per-plane requantization may round non-grid transformed coefficients.
    padded = torch.nn.functional.pad(expected, (0, 128 - 37))
    scale = torch.ldexp(torch.ones_like(encoded.exponents, dtype=torch.float64), encoded.exponents)
    expected_codes = (padded.reshape((tile + 2) ** 2, 3, 1, 128) / scale[..., None]).round()
    torch.testing.assert_close(encoded.codes.long(), expected_codes.reshape(encoded.codes.shape).long(),
                               rtol=0, atol=0)
    assert torch.count_nonzero(encoded.codes[..., 37:]) == 0
    assert encoded.statistics["operand_groups"] == (tile + 2) ** 2 * 3


@pytest.mark.parametrize("tile", [2, 4])
def test_bounded_convolution_matches_materialized_encoded_operands_with_spatial_tails(tile):
    generator = torch.Generator().manual_seed(307)
    source = torch.randint(-1, 2, (2, 5, 5, 7), generator=generator).float()
    weight = torch.zeros(3, 5, 3, 3)
    weight[:, :, 1, 1] = 1
    weights = prepare(transform_weights(weight, transforms(tile, dtype=torch.float32)), 128)
    actual, statistics = convolution(source, weights, tile=tile, tile_batch=3)
    tiles, shape = input_tiles(source, tile)
    encoded = encode(tiles, tile=tile, block=128)
    products = encoded.reconstructed().double() @ weights.reconstructed().double()
    expected = restore_tiles(inverse_outputs(products, transforms(tile)), shape, tile)
    torch.testing.assert_close(actual.double(), expected, rtol=0, atol=1e-5)
    if tile == 2:
        torch.testing.assert_close(actual, torch.nn.functional.conv2d(source, weight, padding=1),
                                   rtol=0, atol=0)
    assert statistics["tile_batches"] > 1
    assert statistics["source_groups"] > 0


def test_zero_group_and_nonfinite_rejection():
    encoded = encode(torch.zeros(2, 3, 4, 4), block=32)
    assert torch.count_nonzero(encoded.codes) == 0
    assert torch.count_nonzero(encoded.exponents) == 0
    with pytest.raises(ValueError, match="finite spatial"):
        encode(torch.full((2, 3, 4, 4), float("nan")))


def test_subgroup_alignment_preserves_small_coefficients_after_large_channel_cancellation():
    source = torch.zeros(1, 64, 4, 4)
    source[:, :32] = 4096
    source[:, 32:, 0, 0] = 1
    coarse = encode(source, block=128)
    fine = encode(source, block=128, source_group=32)
    exact = transform_inputs(source.double(), transforms())
    # The large constant channels cancel in plane0. Fine source scales retain
    # small channels there without requiring multiple scales in the K128 MAC.
    assert torch.count_nonzero(coarse.codes[0, :, 32:64]) == 0
    torch.testing.assert_close(fine.reconstructed()[0, :, 32:64].double(),
                               exact[0, :, 32:64], rtol=0, atol=0)
    assert fine.exponents.shape == (16, 1, 1)
    assert fine.source_exponents.shape == (1, 4)


def test_alignment_handles_empty_padding_and_extreme_subgroup_scale_differences():
    source = torch.zeros(1, 37, 6, 6)
    source[:, :32, 0, 0] = 2.0 ** 30
    source[:, 32:, 0, 0] = 2.0 ** -30
    encoded = encode(source, tile=4, block=128, source_group=32)
    assert torch.isfinite(encoded.reconstructed()).all()
    assert torch.count_nonzero(encoded.codes[..., 37:]) == 0
    with pytest.raises(ValueError):
        encode(source, tile=4, block=128, source_group=33)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_integer_transform_and_requantization_match_cpu_on_cuda():
    source = torch.randn(2, 37, 6, 6, generator=torch.Generator().manual_seed(311))
    cpu = encode(source, tile=4, block=128)
    cuda = encode(source.cuda(), tile=4, block=128)
    torch.testing.assert_close(cuda.codes.cpu(), cpu.codes, rtol=0, atol=0)
    torch.testing.assert_close(cuda.exponents.cpu(), cpu.exponents, rtol=0, atol=0)
