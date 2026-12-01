"""Indexed receiving codes/exponents must equal direct BF16 RNE, not double rounding."""

import os
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from continuation_codec import encode


LIBRARY = os.environ.get('TIE_GATHER_LIBRARY')
pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not LIBRARY,
                                reason='CUDA and explicit TIE_GATHER_LIBRARY required')


@pytest.fixture(scope='module', autouse=True)
def library():
    torch.set_num_threads(4)
    torch.ops.load_library(LIBRARY)


def encoded(values, group):
    cells = encode(values.reshape(1, -1), group=group, header_format='class12')
    return [cells.codes.flatten().cuda(), cells.continuation.flatten().cuda(), cells.headers.packed.flatten().cuda()]


def direct(values, indices, group, block, bits):
    gathered = values.reshape(-1, group)[indices.clamp_min(0)]
    gathered = torch.where(indices[..., None] >= 0, gathered, 0).flatten(1).double()
    maximum = gathered.reshape(len(indices), -1, block).abs().amax(-1)
    ideal = torch.where(maximum > 0, maximum / ((1 << (bits - 1)) - 1), 1)
    exponent = torch.log2(ideal).ceil().to(torch.int32)
    scale = torch.ldexp(torch.ones_like(maximum), exponent).repeat_interleave(block, -1)
    return (gathered / scale).round().to(torch.int8), exponent


def check(values, indices, group, block, bits):
    wanted = direct(values, indices, group, block, bits)
    result = torch.ops.tensor_inference_engine.dyadic_source_gather(
        *encoded(values, group), indices.cuda(), group, block, bits)
    assert torch.equal(result[0].cpu(), wanted[0])
    assert torch.equal(result[1].cpu(), wanted[1])
    assert result[2].cpu().tolist() == [0]


@pytest.mark.parametrize('bits', [6, 7, 8])
def test_all_finite_bf16_words_as_source_cell_maxima_match_independent_direct_rounding(bits):
    words = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    values = words[words.isfinite()][:, None].expand(-1, 16).contiguous()
    assert values.shape == (65280, 16)
    indices = torch.arange(65280, dtype=torch.int64).reshape(-1, 16)
    check(values, indices, 16, 256, bits)


@pytest.mark.parametrize('group,block', [(16, 128), (32, 128), (64, 128), (128, 128),
                                        (16, 256), (32, 256), (64, 256), (128, 256), (256, 256)])
@pytest.mark.parametrize('bits', [6, 7, 8])
def test_repeated_nonmonotonic_cells_implicit_zeros_and_multi_k_match_direct(group, block, bits):
    generator = torch.Generator().manual_seed(49901)
    values = torch.randn(19, group, generator=generator).bfloat16()
    values[0] = 0
    values[1] *= 128
    values[2] *= 1 / 32
    values[3, :4] = torch.tensor([126.5, 127, 127.5, -127.5], dtype=torch.bfloat16)
    indices = torch.randint(-1, 19, (7, 2 * block // group), generator=generator)
    indices[0] = -1
    check(values, indices, group, block, bits)


@pytest.mark.parametrize('corruption', ['index', 'header', 'code'])
def test_invalid_input_is_counted_safely_and_strictly_rejected(corruption):
    values = torch.ones(3, 32, dtype=torch.bfloat16)
    inputs = encoded(values, 32)
    indices = torch.tensor([[0, 1, 2, -1]], device='cuda')
    if corruption == 'index':
        indices[0, 0] = 3
    elif corruption == 'header':
        inputs[2][:3] = 255
    else:
        inputs[0][0] = -128
    result = torch.ops.tensor_inference_engine.dyadic_source_gather(*inputs, indices, 32, 128, 8, False)
    assert result[2].item() > 0
    with pytest.raises(RuntimeError, match='invalid source index, range header or code'):
        torch.ops.tensor_inference_engine.dyadic_source_gather(*inputs, indices, 32, 128)


def test_empty_and_meta_shapes_preserve_the_physical_receiver_contract():
    inputs = encoded(torch.ones(3, 32, dtype=torch.bfloat16), 32)
    indices = torch.empty(0, 8, device='cuda', dtype=torch.int64)
    result = torch.ops.tensor_inference_engine.dyadic_source_gather(*inputs, indices)
    assert result[0].shape == (0, 256) and result[1].shape == (0, 1) and result[2].item() == 0
    meta = torch.ops.tensor_inference_engine.dyadic_source_gather(
        *(value.to('meta') for value in inputs), torch.empty(7, 16, device='meta', dtype=torch.int64))
    assert meta[0].shape == (7, 512) and meta[1].shape == (7, 2) and meta[2].shape == (1,)
    empty = [torch.empty(0, dtype=dtype, device='cuda') for dtype in (torch.int8, torch.uint8, torch.uint8)]
    zeros = torch.ops.tensor_inference_engine.dyadic_source_gather(*empty, torch.full((2, 8), -1, device='cuda'))
    assert not zeros[0].any() and not zeros[1].any() and zeros[2].item() == 0


def test_current_stream_and_graph_replay_reset_deferred_errors():
    inputs = encoded(torch.ones(3, 32, dtype=torch.bfloat16), 32)
    indices = torch.tensor([[0, 1, 2, -1]], device='cuda')
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            torch.ops.tensor_inference_engine.dyadic_source_gather(*inputs, indices, 32, 128, 8, False)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = torch.ops.tensor_inference_engine.dyadic_source_gather(*inputs, indices, 32, 128, 8, False)
    graph.replay()
    assert result[2].item() == 0
    indices[0, 0] = 3
    graph.replay()
    assert result[2].item() == 1
    indices[0, 0] = 0
    graph.replay()
    assert result[2].item() == 0
    wanted = direct(torch.ones(3, 32, dtype=torch.bfloat16), indices.cpu(), 32, 128, 8)
    assert torch.equal(result[0].cpu(), wanted[0]) and torch.equal(result[1].cpu(), wanted[1])


@pytest.mark.parametrize('channels,maximum_group', [(48, 16), (256, 256), (256, 32)])
def test_producer_reader_native_receiving_preserves_every_candidate_and_charges_indices(channels, maximum_group):
    from continuation_grid import use_source_receiver_backend
    from temporal_source_encoding import SourceReader
    generator = torch.Generator(device='cuda').manual_seed(49919)
    source = torch.randn(1, channels, 6, 5, 7, generator=generator, device='cuda').bfloat16()
    options = dict(codec='continuation9', header_format='class12', placement='producer', order='tap-major',
                   producer_maximum_group=maximum_group, pixel_batch=14)
    positions = torch.tensor([0, 3, 14], device='cuda')
    reference = SourceReader(source, **options)
    wanted = reference.read(positions, height=3, width=5, first_frame=1, frames=4, widths=[8, 7, 6])
    with use_source_receiver_backend('engine', LIBRARY):
        reader = SourceReader(source, **options)
        actual = reader.read(positions, height=3, width=5, first_frame=1, frames=4, widths=[8, 7, 6])
    for bits in wanted:
        for first, second in zip(actual[bits], wanted[bits]):
            assert torch.equal(first, second)
    for key in reference.statistics:
        assert reference.statistics[key] == reader.statistics[key], key
    codes = actual[8][0]
    assert reader.statistics['receiver_cell_index_bytes_materialized'] == codes.numel() // reader.grid.group * 8
    assert reader.statistics['producer_receiver_backend'] == 'engine'
