"""Matched controls distinguish source rounding from a different product graph."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from integer_winograd import convolution as integer_convolution, prepare as prepare_integer
from winograd_factor_ablation import Prepared, convolution, multiply, prepare


@pytest.mark.parametrize("tile", [2, 4])
def test_both_quantized_matches_existing_integer_path_with_channel_tails(tile):
    generator = torch.Generator().manual_seed(1511)
    source = torch.randn(1, 37, 5, 7, generator=generator).bfloat16().float()
    weight = torch.randn(3, 37, 3, 3, generator=generator).bfloat16().float()
    weights = prepare(weight, tile=tile)
    expected, _ = integer_convolution(source, weights.integer, tile=tile, tile_batch=3)
    actual, stats = convolution(source, weights, quantize_activation=True,
                                quantize_weight=True, tile_batch=3)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert stats["not_a_physical_fp32_array_mode"]


def test_no_quantization_matches_direct_convolution_and_controls_change_outputs():
    generator = torch.Generator().manual_seed(1513)
    source = torch.randn(1, 5, 5, 7, generator=generator)
    weight = torch.randn(3, 5, 3, 3, generator=generator)
    weights = prepare(weight, tile=2)
    controls = {}
    for activation in (False, True):
        for quantized_weight in (False, True):
            controls[activation, quantized_weight], _ = convolution(
                source, weights, quantize_activation=activation, quantize_weight=quantized_weight)
    expected = torch.nn.functional.conv2d(source, weight, padding=1)
    torch.testing.assert_close(controls[False, False], expected, rtol=1e-5, atol=1e-5)
    assert not torch.equal(controls[False, False], controls[True, False])
    assert not torch.equal(controls[False, False], controls[False, True])


def test_observer_boundary_can_change_an_unrelated_receiving_coordinate():
    coefficients = torch.zeros(1, 256, 1)
    coefficients[0, 1, 0] = 1
    integer = prepare_integer(coefficients)
    weights = Prepared(coefficients, integer, integer.reconstructed(), 2)
    source = torch.zeros(1, 1, 256)
    source[0, 0, 0] = torch.nextafter(torch.tensor(2032.), torch.tensor(float("inf")))
    source[0, 0, 1] = 17
    direct, _ = multiply(source, weights, quantize_activation=True,
                         quantize_weight=False, observer="direct")
    legacy, _ = multiply(source, weights, quantize_activation=True,
                         quantize_weight=False, observer="legacy-log")
    assert float(direct) == 32
    assert float(legacy) == 16
