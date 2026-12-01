"""Packed engine bytes must match the independent finite-BF16 source oracle."""

import os
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from continuation_codec import encode
from range_class_headers import classes, pack12


LIBRARY = os.environ.get('TIE_CODEC_LIBRARY')
pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not LIBRARY,
                                reason='CUDA and explicit TIE_CODEC_LIBRARY build required')


@pytest.fixture(scope='module', autouse=True)
def library():
    torch.set_num_threads(4)
    torch.ops.load_library(LIBRARY)


def expected(values, group):
    encoded = encode(values.cpu(), group=group, header_format='bf16')
    headers = pack12(classes(encoded.headers.maximum).flatten())
    return encoded.codes, encoded.continuation.flatten(), headers


def check(values, group):
    reference = expected(values, group)
    actual = torch.ops.tensor_inference_engine.dyadic_source_encode(values.cuda(), group)
    for value, wanted in zip(actual[:3], reference):
        assert torch.equal(value.cpu(), wanted)
    assert actual[3].cpu().tolist() == [0]


def finite_words():
    raw = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    return raw[raw.isfinite()]


@torch.inference_mode()
def test_every_finite_bf16_word_is_a_cell_maximum_with_exact_packed_side_bits():
    values = finite_words()
    assert len(values) == 65280
    check(values[:, None].expand(-1, 16).contiguous(), 16)


@torch.inference_mode()
@pytest.mark.parametrize('group', [16, 32, 64, 128, 256])
def test_mixed_signs_magnitudes_subnormals_and_ties_match_complete_bytes(group):
    values = finite_words().reshape(-1, 256)
    check(values, group)
    generator = torch.Generator().manual_seed(20261204)
    random = torch.randn(7, 256, generator=generator).bfloat16()
    random[:, ::7] = 0
    random[0, :4] = torch.tensor([126.5, 127, 127.5, -127.5], dtype=torch.bfloat16)
    check(random, group)


@torch.inference_mode()
def test_global_odd_header_pair_is_not_padded_per_pixel_row():
    values = torch.arange(-24, 24, dtype=torch.float32).reshape(1, 48).bfloat16()
    check(values, 16)
    result = torch.ops.tensor_inference_engine.dyadic_source_encode(values.cuda(), 16)
    assert result[2].numel() == 6  # Three headers plus a zero fourth header.
    two = values.expand(2, -1).contiguous()
    check(two, 16)
    assert torch.ops.tensor_inference_engine.dyadic_source_encode(two.cuda(), 16)[2].numel() == 9


@torch.inference_mode()
def test_strict_nonfinite_rejection_and_deferred_counts_reset():
    values = torch.ones(3, 32, device='cuda', dtype=torch.bfloat16)
    values[0, :3] = torch.tensor([float('inf'), -float('inf'), float('nan')], device='cuda')
    with pytest.raises(RuntimeError, match='finite BF16'):
        torch.ops.tensor_inference_engine.dyadic_source_encode(values)
    result = torch.ops.tensor_inference_engine.dyadic_source_encode(values, 32, False)
    assert result[3].cpu().tolist() == [3]
    values.fill_(1)
    assert torch.ops.tensor_inference_engine.dyadic_source_encode(values, 32, False)[3].cpu().tolist() == [0]


@torch.inference_mode()
def test_current_stream_and_graph_replay_have_no_stale_codes_headers_or_counts():
    values = torch.ones(3, 64, device='cuda', dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        values.mul_(3)
        result = torch.ops.tensor_inference_engine.dyadic_source_encode(values, 16, False)
    stream.synchronize()
    for value, wanted in zip(result[:3], expected(values, 16)):
        assert torch.equal(value.cpu(), wanted)
    for _ in range(3):
        torch.ops.tensor_inference_engine.dyadic_source_encode(values, 16, False)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = torch.ops.tensor_inference_engine.dyadic_source_encode(values, 16, False)
    values.mul_(-7)
    graph.replay()
    for value, wanted in zip(replayed[:3], expected(values, 16)):
        assert torch.equal(value.cpu(), wanted)
    assert replayed[3].cpu().tolist() == [0]
    values[0, 0] = float('nan')
    graph.replay()
    assert replayed[3].cpu().tolist() == [1]
    values.fill_(0)
    graph.replay()
    assert replayed[3].cpu().tolist() == [0]
    assert not replayed[0].count_nonzero()


def test_meta_and_empty_shapes_and_invalid_static_contracts():
    result = torch.ops.tensor_inference_engine.dyadic_source_encode(
        torch.empty(1, 48, device='meta', dtype=torch.bfloat16), 16)
    assert [value.shape for value in result] == [(1, 48), (6,), (6,), (1,)]
    empty = torch.ops.tensor_inference_engine.dyadic_source_encode(
        torch.empty(0, 48, device='cuda', dtype=torch.bfloat16), 16)
    assert empty[0].shape == (0, 48) and not empty[1].numel() and not empty[2].numel()
    assert empty[3].cpu().tolist() == [0]
    for group in (0, 8, 24, 512):
        with pytest.raises(RuntimeError, match='aligned to group'):
            torch.ops.tensor_inference_engine.dyadic_source_encode(
                torch.empty(2, 256, device='meta', dtype=torch.bfloat16), group)


@torch.inference_mode()
@pytest.mark.parametrize('channels,maximum_group', [(48, 256), (256, 256), (256, 32)])
def test_native_producer_grid_preserves_global_bytes_and_all_receiving_widths(channels, maximum_group):
    from continuation_grid import encode as encode_grid, use_source_encoder_backend
    from continuation_codec import quantize

    generator = torch.Generator(device='cuda').manual_seed(49773)
    values = torch.randn(1, channels, 5, 5, 7, generator=generator, device='cuda').bfloat16()
    arguments = dict(pixel_batch=14, maximum_group=maximum_group)
    original = encode_grid(values, **arguments)
    with use_source_encoder_backend('engine', LIBRARY):
        actual = encode_grid(values, **arguments)
    for key in ('codes', 'continuation', 'headers'):
        assert torch.equal(getattr(actual, key), getattr(original, key))
    positions = torch.tensor([0, 4, 8], device='cuda')
    first = original.windows(positions, first_frame=1, frames=4)
    second = actual.windows(positions, first_frame=1, frames=4)
    for bits in (8, 7, 6):
        a, b = quantize(first, bits), quantize(second, bits)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
