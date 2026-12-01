"""Containment, metadata and exact integer-product contracts for scale controls."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from block_scale_formats import FORMATS, encode, multiply, prepare, scales


@pytest.mark.parametrize("format", FORMATS)
def test_scales_contain_boundaries_zeros_and_values_over_many_orders(format):
    maximum = torch.cat((torch.tensor([0., 127., 2032., 2032.0001220703125]),
                         torch.logspace(-25, 25, 200)))
    result = scales(maximum, format)
    assert result.dtype == torch.float32
    assert (result.double() * 127 >= maximum.double()).all()
    assert result[0] == 1
    if format == "dyadic3":
        fraction, _ = torch.frexp(result)
        assert torch.equal(fraction * 16, (fraction * 16).round())
        assert (result.double() <= torch.where(maximum > 0, maximum.double() / 127, 1) * 1.125).all()


@pytest.mark.parametrize("format", FORMATS)
def test_group_zero_and_quantization_error_bound(format):
    values = torch.stack((torch.zeros(256), torch.linspace(-3.3, 3.3, 256)))
    codes, scale = encode(values, format)
    reconstructed = codes.float() * scale[:, None]
    assert not codes[0].any()
    assert ((values - reconstructed).abs() <= scale[:, None] * .50001).all()


@pytest.mark.parametrize("activation_format", FORMATS)
@pytest.mark.parametrize("weight_format", FORMATS)
def test_integer_partials_match_explicit_int64_products_with_tails(activation_format, weight_format):
    generator = torch.Generator().manual_seed(1517)
    source = torch.randn(2, 3, 281, generator=generator)
    weight = torch.randn(2, 281, 7, generator=generator)
    prepared = prepare(weight, weight_format)
    result, stats = multiply(source, prepared, activation_format)
    grouped = torch.nn.functional.pad(source, (0, 231)).reshape(2, 3, 2, 256)
    codes, scale = encode(grouped, activation_format)
    expected = None
    for index in range(2):
        integer = torch.bmm(codes[:, :, index].long(),
                            prepared.codes[:, index * 256:(index + 1) * 256].long())
        partial = integer.float() * scale[:, :, index, None] * prepared.scales[:, index, None]
        expected = partial if expected is None else expected + partial
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert stats["integer_partial_vectors"] == 12
    assert stats["activation_scale_logical_bits"] == 12 * FORMATS[activation_format]
    assert stats["output_dequant_scalar_multiplications"] == 168


@pytest.mark.parametrize("value", [-1., float("nan"), float("inf"), 1e-40])
def test_observer_rejects_unsupported_domain(value):
    with pytest.raises(ValueError):
        scales(torch.tensor([value]), "linear")


@pytest.mark.parametrize("limit", [42, 63, 127])
@pytest.mark.parametrize("format", ["pot", "dyadic3", "linear"])
def test_explicit_code_bound_contains_nextafter_maximum(limit, format):
    maximum = torch.tensor([0.0, 0.125, 1.0, 32.0, 2032.0], dtype=torch.float32)
    maximum[1:] = torch.nextafter(maximum[1:], torch.full_like(maximum[1:], float("inf")))
    scale = scales(maximum, format, limit=limit)
    assert (scale.double() * limit >= maximum.double()).all()
    assert scale[0] == 1
    if limit == 127:
        assert torch.equal(scale, scales(maximum, format))
