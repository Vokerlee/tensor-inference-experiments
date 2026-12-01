"""Packed state is checked against independent scalar fields and BF16 oracles."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from continuation_codec import encode as encode_cells, quantize
from continuation_grid import encode
from packed_causal_frame import PackedFrame, compress, pack_signed, unpack_signed
from range_class_headers import unpack12


@pytest.mark.parametrize('bits', range(2, 9))
def test_byte_crossings_against_scalar_integer_assembly(bits):
    limit = (1 << (bits - 1)) - 1
    values = torch.tensor(list(range(-limit, limit + 1)) * 3, dtype=torch.int8)
    expected = sum((int(value) & ((1 << bits) - 1)) << (index * bits) for index, value in enumerate(values))
    raw = expected.to_bytes((values.numel() * bits + 7) // 8, 'little')
    packed = pack_signed(values, bits)
    assert bytes(packed.tolist()) == raw
    assert torch.equal(unpack_signed(packed, bits, values.numel()), values)


@pytest.mark.parametrize('bits', [2, 3, 4, 6, 7])
@pytest.mark.parametrize('channels', [48, 256])
def test_approximate_cache_matches_direct_bf16_quantization_and_native_carrier(bits, channels):
    torch.manual_seed(7337)
    values = torch.randn(1, channels, 1, 4, 6).bfloat16()
    values[:, :, :, 0] = 0
    original = encode(values, maximum_group=128)
    packed = compress(original, bits)
    assert isinstance(packed, PackedFrame)
    pixels = values.permute(0, 2, 3, 4, 1).reshape(-1, channels)
    direct, exponent = quantize(encode_cells(pixels, group=original.group), bits, block=original.group)
    assert torch.equal(unpack_signed(packed.codes, bits, values.numel()).reshape_as(direct), direct)
    approximate = torch.ldexp(direct.float(), exponent.repeat_interleave(original.group, -1)).bfloat16()
    approximate = approximate.reshape(1, 1, 4, 6, channels).permute(0, 4, 1, 2, 3)
    expected = encode(approximate, maximum_group=128)
    carrier = packed.native_carrier()
    assert torch.equal(carrier.codes, expected.codes)
    # Zero q has no meaningful unique halfway side; both forms set it false.
    assert torch.equal(carrier.continuation, expected.continuation)
    assert torch.equal(carrier.headers, expected.headers)
    assert packed.payload_bytes == (values.numel() * bits + 7) // 8 + original.headers.numel()
    assert packed.codes.untyped_storage().nbytes() == packed.codes.numel()
    assert not any(isinstance(value, torch.Tensor) and value.dtype == torch.bfloat16 for value in vars(packed).values())


def test_bf16_upper_endpoint_falls_back_and_width8_preserves_source():
    values = torch.full((1, 16, 1, 2, 2), torch.finfo(torch.bfloat16).max, dtype=torch.bfloat16)
    original = encode(values, maximum_group=16)
    assert compress(original, 2) is original
    assert compress(original, 8) is original


def test_subnormal_classes_remain_exact_and_finite():
    values = torch.full((1, 16, 1, 2, 2), 2.0 ** -133, dtype=torch.bfloat16)
    original = encode(values, maximum_group=16)
    for bits in (2, 4, 6):
        packed = compress(original, bits)
        assert isinstance(packed, PackedFrame)
        assert torch.equal(packed.native_carrier().headers, original.headers)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='bounded exhaustive BF16 sweep uses CUDA')
@pytest.mark.parametrize('bits', range(2, 9))
def test_all_bf16_magnitudes_below_upper_endpoint_match_approximate_range_headers(bits):
    # Every positive normal/subnormal BF16 encoding below2^126, both signs.
    # Upper endpoint fallback is checked separately. Two signs in each cell
    # exercise signed ties, and halved entries add lower-magnitude values.
    raw = torch.arange(0x7e80, device='cuda', dtype=torch.int16)
    magnitudes = raw.view(torch.bfloat16)
    pixels = magnitudes[:, None].expand(-1, 16).clone()
    pixels[:, 1::2] *= -1
    pixels[:, 2::4] *= .5
    source = pixels.T.reshape(1, 16, 1, 1, -1)
    original = encode(source, maximum_group=16)
    packed = compress(original, bits, preserve_original_rounding=False)
    assert isinstance(packed, PackedFrame)
    direct, exponents = quantize(encode_cells(pixels, group=16), bits, block=16)
    values = torch.ldexp(direct.float(), exponents.repeat_interleave(16, -1)).bfloat16()
    expected = encode(values.T.reshape_as(source), maximum_group=16)
    actual = packed.native_carrier()
    assert torch.equal(actual.codes, expected.codes)
    assert torch.equal(actual.continuation, expected.continuation)
    assert torch.equal(actual.headers, expected.headers)
