"""Persistent frame ownership must not retain an entire producer chunk."""

from pathlib import Path
import os
import sys

import pytest
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from continuation_grid import encode, use_source_encoder_backend, use_source_receiver_backend
from encoded_frame_history import EncodedFrameCache, payload
from temporal_convolution import convolution, prepare
from winograd_streaming import use_product_backend


LIBRARY = Path(os.environ.get('TIE_GATHER_LIBRARY', str(Path(__file__).resolve().parents[1] / 'deps/tensor-inference-engine/build-recode/libtensor_inference_engine_torch.so')))


def test_retained_frames_own_separate_integer_storage_without_hidden_chunk_views():
    cache = EncodedFrameCache(4)
    source = torch.ones(1, 48, 4, 4, 4, dtype=torch.bfloat16)
    view = cache.begin(source, None)
    allocations = [frame.codes.untyped_storage()._cdata for frame in cache.pending]
    assert len(set(allocations)) == 4
    history = cache.commit()
    assert len(history.frames) == 2 and cache.pending is None
    for frame in history.frames:
        assert frame.codes.untyped_storage().nbytes() == frame.codes.numel()
        assert frame.continuation.untyped_storage().nbytes() == frame.continuation.numel()
        assert frame.headers.untyped_storage().nbytes() == frame.headers.numel()
    assert cache.retained_bytes() == sum(payload(frame) for frame in history.frames)
    assert view.statistics()['encoded_cache_copy_write_bytes'] == 0
    cache.clear()
    assert cache.retained_bytes() == 0
    with pytest.raises(ValueError, match='foreign'):
        cache.begin(source, history)


@pytest.mark.skipif(not torch.cuda.is_available() or not LIBRARY.exists(), reason='native source-gather library and CUDA required')
@pytest.mark.parametrize('algorithm', ['two-tap', 'hybrid'])
@pytest.mark.parametrize('channels', [48, 256])
def test_segmented_history_matches_raw_late_candidates_and_complete_convolution_bytes(algorithm, channels):
    generator = torch.Generator(device='cuda').manual_seed(88735)
    kernel = torch.randn(17, channels, 3, 3, 3, generator=generator, device='cuda').bfloat16() * .02
    weights = prepare(kernel, bits=7, order='tap-major', algorithm=algorithm)
    cache, history, raw_history = EncodedFrameCache(4), None, None
    positions = torch.arange(20, device='cuda', dtype=torch.int64)
    options = dict(bits=8, zero_aware=True, source_codec='continuation9', source_header_format='class12',
                   source_placement='producer', producer_maximum_group=128, tile_batch=7)
    if algorithm == 'hybrid':
        options['adaptive_minimum_bits'] = 7
    with (use_source_encoder_backend('engine', LIBRARY), use_source_receiver_backend('engine', LIBRARY),
          use_product_backend('engine', LIBRARY)):
        for frames in (1, 1, 4, 2, 1):
            current = torch.randn(1, channels, frames, 4, 5, generator=generator, device='cuda').bfloat16()
            view = cache.begin(current, history)
            raw = current if raw_history is None else torch.cat((raw_history, current), dim=2)
            missing = 2 if raw_history is None else 2 - raw_history.shape[2]
            raw = functional.pad(raw, (1, 1, 1, 1, missing, 0))
            control = encode(raw, maximum_group=128)
            for first in range(0, frames, 2):
                count = 4 if first + 1 < frames else 3
                a, _ = view.native_candidates(positions, first_frame=first, frames=count, widths=(6, 7, 8))
                b, _ = control.native_candidates(positions, first_frame=first, frames=count, widths=(6, 7, 8))
                for bits in (6, 7, 8):
                    assert all(torch.equal(x, y) for x, y in zip(a[bits], b[bits]))
            actual, stats = convolution(view, weights, **options)
            expected, other = convolution(raw, weights, **options)
            assert actual.view(torch.int16).cpu().numpy().tobytes() == expected.view(torch.int16).cpu().numpy().tobytes()
            for key in ('integer_partial_vectors', 'selected_precision_row_k_n_groups', 'algorithm_row_k_n_groups'):
                assert stats.get(key) == other.get(key)
            assert stats['source_values_max_observed'] == current.numel()
            raw_history = (current if raw_history is None else torch.cat((raw_history, current), dim=2))[:, :, -2:].clone()
            history = cache.commit()


@pytest.mark.skipif(not torch.cuda.is_available() or not LIBRARY.exists(), reason='native source-gather library and CUDA required')
@pytest.mark.parametrize('bits', [4, 6, 8])
@pytest.mark.parametrize('packed_receiver', [False, True])
def test_packed_history_candidates_match_independently_rounded_cache(bits, packed_receiver):
    from continuation_codec import encode as encode_cells, quantize
    from packed_causal_frame import PackedFrame
    torch.manual_seed(27781)
    cache, history, raw_history = EncodedFrameCache(4, retained_bits=bits, packed_receiver=packed_receiver, plain_int8=bits == 8), None, None
    positions = torch.arange(20, device='cuda', dtype=torch.int64)
    with use_source_encoder_backend('engine', LIBRARY), use_source_receiver_backend('engine', LIBRARY):
        for count in (1, 1, 4, 1):
            current = torch.randn(1, 48, count, 4, 5, device='cuda').bfloat16()
            view = cache.begin(current, history)
            raw = current if raw_history is None else torch.cat((raw_history, current), dim=2)
            raw = functional.pad(raw, (1, 1, 1, 1, 2 if raw_history is None else 2 - raw_history.shape[2], 0))
            control = encode(raw, maximum_group=128)
            a, _ = view.native_candidates(positions, first_frame=0, frames=min(count + 2, 4), widths=(6, 7, 8))
            b, _ = control.native_candidates(positions, first_frame=0, frames=min(count + 2, 4), widths=(6, 7, 8))
            for width in (6, 7, 8):
                assert all(torch.equal(x, y) for x, y in zip(a[width], b[width]))
            if packed_receiver:
                assert view.statistics()['encoded_history_carrier_temporary_bytes'] == 0
                assert all(isinstance(frame, PackedFrame) for frame in view.frame_sources if frame is not None and not any(frame is pending for pending in cache.pending))
            history = cache.commit()
            assert all(isinstance(frame, PackedFrame) for frame in history.frames)
            assert cache.retained_bytes() == len(history.frames) * (48 * 4 * 5 * bits // 8 + 4 * 5 * 3 * 3 // 2)
            pixels = current.permute(0, 2, 3, 4, 1).reshape(-1, 48)
            q, scale = quantize(encode_cells(pixels, group=16), bits, block=16)
            rounded = torch.ldexp(q.float(), scale.repeat_interleave(16, -1)).bfloat16()
            rounded = rounded.reshape(1, count, 4, 5, 48).permute(0, 4, 1, 2, 3)
            raw_history = (rounded if raw_history is None else torch.cat((raw_history, rounded), dim=2))[:, :, -2:].clone()
