"""Encoded history preserves delayed RNE through short chunks and ring wraps."""

from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from continuation_grid import encode, use_source_encoder_backend, use_source_receiver_backend
from encoded_causal_ring import EncodedCausalRing, HistoryToken
from temporal_convolution import convolution, prepare
from winograd_streaming import use_product_backend


LIBRARY = Path(__file__).resolve().parents[1] / 'deps/tensor-inference-engine/build-recode/libtensor_inference_engine_torch.so'


def test_cpu_ring_owns_only_integer_state_and_rejects_stale_unconsumed_views():
    ring = EncodedCausalRing(2, pixel_batch=8)
    source = torch.arange(48 * 2 * 4 * 4, dtype=torch.float32).reshape(1, 48, 2, 4, 4).bfloat16()
    view = ring.begin(source, None)
    with pytest.raises(ValueError, match='unconsumed'):
        ring.begin(source, None)
    indices = view.receiver_indices(torch.tensor([0, 5, 15]), first_frame=0, frames=4)
    assert (indices == -1).any() and (indices >= 0).any()
    assert view.statistics()['raw_bf16_history_retained_values'] == 0
    assert all(value.dtype in (torch.int8, torch.uint8) for value in (ring.codes, ring.side, ring.headers))
    history = ring.commit()
    assert isinstance(history, HistoryToken) and history.frames == 2
    with pytest.raises(ValueError, match='consumed'):
        view.receiver_indices(torch.tensor([0]), first_frame=0, frames=4)
    with pytest.raises(ValueError, match='foreign'):
        ring.begin(source, HistoryToken(-1, history.generation, 2))


def test_aborted_views_cannot_be_reactivated_by_a_later_chunk():
    ring = EncodedCausalRing(1, pixel_batch=8)
    source = torch.ones(1, 48, 1, 4, 4, dtype=torch.bfloat16)
    old = ring.begin(source, None)
    ring.abort()
    current = ring.begin(source, None)
    current.receiver_indices(torch.tensor([0]), first_frame=0, frames=3)
    with pytest.raises(ValueError, match='consumed'):
        old.receiver_indices(torch.tensor([0]), first_frame=0, frames=3)


@pytest.mark.skipif(not torch.cuda.is_available() or not LIBRARY.exists(), reason='native source-gather library and CUDA required')
def test_plain_preencoded_grid_does_not_need_tensor_device_attributes():
    raw = torch.ones(1, 48, 3, 5, 6, device='cuda', dtype=torch.bfloat16)
    kernel = torch.ones(7, 48, 3, 3, 3, device='cuda', dtype=torch.bfloat16) * .001
    weights = prepare(kernel, bits=7, order='tap-major', algorithm='two-tap')
    options = dict(bits=8, zero_aware=True, source_codec='continuation9', source_header_format='class12',
                   source_placement='producer', producer_maximum_group=128)
    with (use_source_encoder_backend('engine', LIBRARY), use_source_receiver_backend('engine', LIBRARY),
          use_product_backend('engine', LIBRARY)):
        grid = encode(raw, maximum_group=128)
        actual, _ = convolution(grid, weights, **options)
        expected, _ = convolution(raw, weights, **options)
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available() or not LIBRARY.exists(), reason='native source-gather library and CUDA required')
@pytest.mark.parametrize('channels', [48, 128, 256])
@pytest.mark.parametrize('encoder', ['torch', 'engine'])
def test_full_candidate_bytes_match_raw_late_source_across_cache_wraps(channels, encoder):
    torch.ops.load_library(str(LIBRARY))
    generator = torch.Generator(device='cuda').manual_seed(88731)
    ring = EncodedCausalRing(4, pixel_batch=8)
    history, raw_history = None, None
    positions = torch.arange(20, device='cuda', dtype=torch.int64)
    with use_source_encoder_backend(encoder, LIBRARY):
        for frames in (1, 1, 4, 2, 1, 4, 1):
            current = torch.randn(1, channels, frames, 4, 5, device='cuda', generator=generator).bfloat16()
            current[:, -1, -1, -1, -1] = 1000
            view = ring.begin(current, history)
            raw = current if raw_history is None else torch.cat((raw_history, current), dim=2)
            missing = 2 if raw_history is None else 2 - raw_history.shape[2]
            raw = functional.pad(raw, (1, 1, 1, 1, missing, 0))
            control = encode(raw, maximum_group=128, pixel_batch=8)
            for first in range(0, frames, 2):
                count = 4 if first + 1 < frames else 3
                actual, _ = view.native_candidates(positions, first_frame=first, frames=count, widths=(6, 7, 8))
                expected, _ = control.native_candidates(positions, first_frame=first, frames=count, widths=(6, 7, 8))
                for bits in (6, 7, 8):
                    for a, b in zip(actual[bits], expected[bits]):
                        assert a.dtype == b.dtype and a.cpu().numpy().tobytes() == b.cpu().numpy().tobytes()
            raw_history = (current if raw_history is None else torch.cat((raw_history, current), dim=2))[:, :, -2:].clone()
            history = ring.commit()
            assert history.frames == raw_history.shape[2]


@pytest.mark.skipif(not torch.cuda.is_available() or not LIBRARY.exists(), reason='native source-gather library and CUDA required')
@pytest.mark.parametrize('algorithm', ['two-tap', 'hybrid'])
def test_native_convolution_consumes_encoded_history_without_a_raw_source_tensor(algorithm):
    generator = torch.Generator(device='cuda').manual_seed(88732)
    kernel = torch.randn(17, 48, 3, 3, 3, generator=generator, device='cuda').bfloat16() * .02
    weights = prepare(kernel, bits=7, order='tap-major', algorithm=algorithm)
    ring = EncodedCausalRing(4)
    history, raw_history = None, None
    options = dict(bits=8, zero_aware=True, source_codec='continuation9', source_header_format='class12',
                   source_placement='producer', producer_maximum_group=128, tile_batch=7)
    if algorithm == 'hybrid':
        options['adaptive_minimum_bits'] = 7
    with (use_source_encoder_backend('engine', LIBRARY), use_source_receiver_backend('engine', LIBRARY),
          use_product_backend('engine', LIBRARY)):
        for frames in (1, 1, 4, 1):
            current = torch.randn(1, 48, frames, 4, 5, generator=generator, device='cuda').bfloat16()
            view = ring.begin(current, history)
            raw = current if raw_history is None else torch.cat((raw_history, current), dim=2)
            missing = 2 if raw_history is None else 2 - raw_history.shape[2]
            raw = functional.pad(raw, (1, 1, 1, 1, missing, 0))
            actual, stats = convolution(view, weights, **options)
            expected, control = convolution(raw, weights, **options)
            assert actual.view(torch.int16).cpu().numpy().tobytes() == expected.view(torch.int16).cpu().numpy().tobytes()
            for key in ('integer_partial_vectors', 'fast_rows_k_n_groups', 'direct_rows_k_n_groups',
                        'selected_precision_row_k_n_groups', 'algorithm_row_k_n_groups'):
                assert stats.get(key) == control.get(key)
            assert stats['source_values_max_observed'] == current.numel()
            assert stats['raw_bf16_history_retained_values'] == 0
            raw_history = (current if raw_history is None else torch.cat((raw_history, current), dim=2))[:, :, -2:].clone()
            history = ring.commit()
