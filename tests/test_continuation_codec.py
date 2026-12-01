"""Exact scalar rounding continuation, including ties and BF16 bit patterns."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from continuation_codec import encode, quantize, recode


def reference(values, exponents, block):
    scale = torch.ldexp(torch.ones_like(exponents, dtype=torch.float64), exponents)
    return (values.double().reshape(*values.shape[:-1], -1, block) / scale[..., None]).round().flatten(-2).to(torch.int8)


def test_halfway_neighborhoods_recover_direct_rounding_at_every_coarser_grid():
    values = torch.arange(-127, 128).double()[:, None] + torch.tensor([-.5, -.375, -.125, 0, .125, .375, .5])
    values = values[values.abs() <= 127]
    source = torch.zeros(values.numel(), 32, dtype=torch.bfloat16)
    source[:, 0], source[:, -1] = values.bfloat16(), 127
    cells = encode(source)
    assert (cells.headers.maximum == 127).all()
    for shift in range(10):
        exponents = torch.full((source.shape[0], 1), shift, dtype=torch.int32)
        actual = recode(cells, exponents, block=32)
        torch.testing.assert_close(actual, reference(source, exponents, 32), rtol=0, atol=0)
    # Ordinary double rounding loses the original side of a coarse tie.
    source = torch.zeros(1, 32, dtype=torch.bfloat16)
    source[0, 0], source[0, -1] = 1.25, 127
    cells = encode(source)
    assert cells.codes[0, 0] == 1
    assert recode(cells, torch.ones(1, 1, dtype=torch.int32), block=32)[0, 0] == 1
    assert (cells.codes.float() / 2).round()[0, 0] == 0


@pytest.mark.parametrize("header_format", ["bf16", "class12"])
def test_all_finite_bf16_patterns_continue_correctly_across_all_coarser_shifts(header_format):
    values = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
    values = values[torch.isfinite(values)][:, None]
    cells = encode(values, group=1, header_format=header_format)
    fine = cells.headers.exponents(8)
    for shift in range(1, 10):
        target = fine + shift
        actual = recode(cells, target, block=1)
        torch.testing.assert_close(actual, reference(values, target, 1), rtol=0, atol=0)


@pytest.mark.parametrize("bits", list(range(2, 9)))
@pytest.mark.parametrize("header_format", ["bf16", "class12"])
def test_complete_cell_regrouping_preserves_direct_receiver_quantization(bits, header_format):
    generator = torch.Generator().manual_seed(1601)
    values = torch.randn(4, 7, 512, generator=generator).bfloat16()
    values[0] = 0
    cells = encode(values, header_format=header_format)
    codes, exponents = quantize(cells, bits, block=256)
    torch.testing.assert_close(codes, reference(values, exponents, 256), rtol=0, atol=0)
    expected = .59375 if header_format == "bf16" else .5859375
    assert cells.payload_bytes / (2 * values.numel()) == expected


def test_finer_receiver_grid_and_fragmented_source_cells_are_rejected():
    cells = encode(torch.ones(1, 256, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="finer grid"):
        recode(cells, torch.full((1, 1), -20, dtype=torch.int32))
    with pytest.raises(ValueError, match="complete source"):
        quantize(cells, 7, block=16)


def test_plain_eight_bit_control_drops_side_payload_and_exposes_double_rounding():
    values = torch.zeros(1, 256, dtype=torch.bfloat16)
    values[0, 0], values[0, 31] = 1.25, 127
    cells = encode(values, with_continuation=False)
    correct = encode(values)
    exponent = torch.ones(1, 1, dtype=torch.int32)
    assert cells.continuation is None
    assert cells.payload_bytes == 272
    assert correct.payload_bytes == 304
    plain = recode(cells, exponent)
    restored = recode(correct, exponent)
    assert plain[0, 0] == 0 and restored[0, 0] == 1
    expected = (cells.codes.float() / 2).round().to(torch.int8)
    # Other zero source cells have a different fine exponent; their output
    # is still zero, so this independently fixes the entire expected vector.
    torch.testing.assert_close(plain, expected, rtol=0, atol=0)
