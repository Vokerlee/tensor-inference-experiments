"""Packed native receiving must equal an independent decoded BF16/POT oracle."""

import os
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from packed_causal_frame import pack_signed
from range_class_headers import encode as encode_headers
from test_dyadic_gather_cuda import direct


LIBRARY = os.environ.get('TIE_GATHER_LIBRARY')
pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not LIBRARY,
                                reason='CUDA and explicit packed-gather library required')


@pytest.fixture(scope='module', autouse=True)
def library():
    torch.ops.load_library(LIBRARY)


def inputs(group, bits):
    generator = torch.Generator().manual_seed(99182)
    q = torch.randint(-(1 << (bits - 1)) + 1, (1 << (bits - 1)), (19, group), generator=generator, dtype=torch.int8)
    q[:, 0] = (1 << (bits - 1)) - 1
    q[0] = 0
    exponents = torch.randint(-6, 7, (19, 1), generator=generator, dtype=torch.int32)
    values = torch.ldexp(q.float(), exponents).bfloat16()
    codes = pack_signed(q.cuda().flatten(), bits)
    headers = encode_headers(values.abs().amax(-1)).packed.cuda()
    return codes, headers, values


@pytest.mark.parametrize('group,block', [(16, 128), (32, 128), (64, 128), (128, 128),
                                        (16, 256), (32, 256), (64, 256), (128, 256), (256, 256)])
@pytest.mark.parametrize('source_bits', range(2, 9))
@pytest.mark.parametrize('bits', [6, 7, 8])
def test_packed_codes_multi_k_nonmonotonic_zero_cells_and_all_widths(group, block, source_bits, bits):
    codes, headers, values = inputs(group, source_bits)
    indices = torch.randint(-1, 19, (7, 2 * block // group), generator=torch.Generator().manual_seed(8725))
    indices[0] = -1
    expected = direct(values, indices, group, block, bits)
    actual = torch.ops.tensor_inference_engine.dyadic_integer_gather(
        codes, headers, indices.cuda(), source_bits, group, block, bits)
    assert actual[0].dtype == torch.int8
    assert torch.equal(actual[0].cpu(), expected[0])
    assert torch.equal(actual[1].cpu(), expected[1])
    assert actual[2].item() == 0


@pytest.mark.parametrize('corruption', ['index', 'header', 'code', 'region'])
def test_invalid_packed_fields_are_counted_and_strictly_rejected(corruption):
    codes, headers, _ = inputs(32, 4)
    indices = torch.tensor([[0, 1, 2, -1]], device='cuda')
    if corruption == 'index':
        indices[0, 0] = 19
    elif corruption == 'header':
        headers[:3] = 255
    elif corruption == 'region':
        headers[0] = 11  # Nonzero header with region3, impossible for exactINT4.
    else:
        codes[0] = 8  # Prohibited most-negative two's-complement code.
    actual = torch.ops.tensor_inference_engine.dyadic_integer_gather(codes, headers, indices, 4, 32, 128, 8, False)
    assert actual[2].item() > 0
    with pytest.raises(RuntimeError, match='invalid source index, range header or code'):
        torch.ops.tensor_inference_engine.dyadic_integer_gather(codes, headers, indices, 4, 32, 128)


def test_meta_empty_sources_and_current_stream_graph_replay():
    codes, headers, _ = inputs(32, 3)
    indices = torch.tensor([[0, 1, 2, -1]], device='cuda')
    meta = torch.ops.tensor_inference_engine.dyadic_integer_gather(
        codes.to('meta'), headers.to('meta'), indices.to('meta'), 3, 32, 128)
    assert meta[0].dtype == torch.int8 and meta[0].shape == (1, 128)
    empty = torch.empty(0, dtype=torch.uint8, device='cuda')
    zeros = torch.ops.tensor_inference_engine.dyadic_integer_gather(
        empty, empty, torch.full((2, 4), -1, device='cuda'), 3, 32, 128)
    assert not zeros[0].any() and not zeros[1].any() and zeros[2].item() == 0
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            torch.ops.tensor_inference_engine.dyadic_integer_gather(codes, headers, indices, 3, 32, 128, 8, False)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = torch.ops.tensor_inference_engine.dyadic_integer_gather(codes, headers, indices, 3, 32, 128, 8, False)
    graph.replay()
    assert actual[2].item() == 0
    indices[0, 0] = 19
    graph.replay()
    assert actual[2].item() == 1
    indices[0, 0] = 0
    graph.replay()
    assert actual[2].item() == 0


@pytest.mark.parametrize('packed', [False, True])
@pytest.mark.parametrize('sign', [-1, 1])
def test_inconsistent_range_metadata_cannot_emit_a_code_outside_target_precision(packed, sign):
    # Header says maximum1, but code127 on its source8 grid represents nearly2.
    # The header is syntactically valid; the resulting INT6 code32 is not.
    headers = encode_headers(torch.ones(1, dtype=torch.bfloat16)).packed.cuda()
    codes = torch.full((32,), sign * 127, dtype=torch.int8, device='cuda')
    indices = torch.tensor([[0, -1, -1, -1]], device='cuda')
    if packed:
        arguments = (codes.view(torch.uint8), headers, indices, 8, 32, 128, 6)
        operation = torch.ops.tensor_inference_engine.dyadic_integer_gather
    else:
        arguments = (codes, torch.zeros(4, dtype=torch.uint8, device='cuda'), headers, indices, 32, 128, 6)
        operation = torch.ops.tensor_inference_engine.dyadic_source_gather
    actual = operation(*arguments, False)
    assert actual[2].item() == 32
    assert not actual[0].any()
    with pytest.raises(RuntimeError, match='invalid source index, range header or code'):
        operation(*arguments)
