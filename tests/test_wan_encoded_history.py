"""Native residual arithmetic and chunk cache indices survive encoded history."""

from pathlib import Path
import os
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from continuation_grid import use_source_encoder_backend, use_source_receiver_backend
from encoded_frame_history import FrameHistory
from temporal_convolution import prepare
from wan_encoded_history import changed_residuals
from wan_temporal_decoder import changed
from winograd_streaming import use_product_backend


LIBRARY = Path(os.environ.get('TIE_GATHER_LIBRARY', str(Path(__file__).resolve().parents[1] / 'deps/tensor-inference-engine/build-recode/libtensor_inference_engine_torch.so')))


class OneBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from diffusers.models.autoencoders.autoencoder_kl_wan import WanResidualBlock
        self.decoder = torch.nn.Module()
        self.decoder.block = WanResidualBlock(32, 48)
        self.clear_cache()

    def clear_cache(self):
        self._feat_map = [None, None]

    def forward(self, value):
        index = [0]
        result = self.decoder.block(value, feat_cache=self._feat_map, feat_idx=index)
        assert index == [2]
        return result


@pytest.mark.skipif(not torch.cuda.is_available() or not LIBRARY.exists(), reason='native source-gather library and CUDA required')
@pytest.mark.parametrize('algorithm', ['two-tap', 'hybrid'])
@torch.inference_mode()
def test_complete_native_residual_outputs_and_feature_indices_match_raw_history(algorithm):
    torch.manual_seed(88736)
    model = OneBlock().eval().requires_grad_(False).to('cuda', torch.bfloat16)
    chunks = [torch.randn(1, 32, frames, 4, 5, device='cuda', dtype=torch.bfloat16) for frames in (1, 1, 4, 1)]
    layers = {name: layer for name, layer in model.decoder.named_modules() if name.endswith(('.conv1', '.conv2'))}
    prepared = {name: prepare(layer.weight, bits=7, order='tap-major', algorithm=algorithm) for name, layer in layers.items()}
    minimum = 7 if algorithm == 'hybrid' else None
    options = dict(bits=8, tile_batch=7, force_direct=False, zero_aware=True, adaptive_minimum_bits=minimum,
                   source_codec='continuation9', source_header_format='class12', source_placement='producer',
                   producer_maximum_group=128)
    normal, encoded = {'case': 'test', 'calls': []}, {'case': 'test', 'calls': []}
    raw_options = {key: value for key, value in options.items() if key != 'adaptive_minimum_bits'}
    raw_options.update(minimum_bits=minimum, singleton_bits=None, headroom_policy='dynamic')
    with (use_source_encoder_backend('engine', LIBRARY), use_source_receiver_backend('engine', LIBRARY),
          use_product_backend('engine', LIBRARY)):
        with changed(layers, prepared, normal, **raw_options):
            expected = [model(chunk) for chunk in chunks]
        assert all(isinstance(value, torch.Tensor) for value in model._feat_map)
        model.clear_cache()
        with changed_residuals(model, prepared, {name: 4 for name in layers}, encoded, convolution_options=options):
            actual = []
            for chunk in chunks:
                actual.append(model(chunk))
                assert all(isinstance(value, FrameHistory) for value in model._feat_map)
        assert model._feat_map == [None, None]
    for first, second in zip(actual, expected):
        assert first.view(torch.int16).cpu().numpy().tobytes() == second.view(torch.int16).cpu().numpy().tobytes()
    for first, second in zip(encoded['calls'], normal['calls']):
        for key in ('layer', 'input_shape', 'cache_shape', 'output_shape', 'integer_partial_vectors',
                    'selected_precision_row_k_n_groups', 'algorithm_row_k_n_groups'):
            assert first.get(key) == second.get(key)
        assert first['unmodified_raw_cache_bytes_observed'] == 0


@pytest.mark.skipif(not torch.cuda.is_available() or not LIBRARY.exists(), reason='native source-gather library and CUDA required')
@pytest.mark.parametrize('packed_receiver', [False, True])
@torch.inference_mode()
def test_packed_residual_cache_changes_future_outputs_and_records_actual_state(packed_receiver):
    from packed_causal_frame import PackedFrame
    torch.manual_seed(88736)
    model = OneBlock().eval().requires_grad_(False).to('cuda', torch.bfloat16)
    chunks = [torch.randn(1, 32, 1, 4, 5, device='cuda', dtype=torch.bfloat16) for _ in range(3)]
    layers = {name: layer for name, layer in model.decoder.named_modules() if name.endswith(('.conv1', '.conv2'))}
    prepared = {name: prepare(layer.weight, bits=7, order='tap-major', algorithm='two-tap') for name, layer in layers.items()}
    options = dict(bits=8, tile_batch=7, zero_aware=True, source_codec='continuation9',
                   source_header_format='class12', source_placement='producer', producer_maximum_group=128)
    results = []
    with (use_source_encoder_backend('engine', LIBRARY), use_source_receiver_backend('engine', LIBRARY),
          use_product_backend('engine', LIBRARY)):
        for bits in (8, 4):
            record = {'calls': []}
            with changed_residuals(model, prepared, {name: 1 for name in layers}, record,
                                   convolution_options=options, retained_bits=bits, packed_receiver=packed_receiver and bits != 8) as states:
                output = [model(chunk) for chunk in chunks]
                if bits == 4:
                    assert all(isinstance(frame, PackedFrame) for state in states.values() for frame in state.history.frames)
                    assert all(row['encoded_cache_source9_fallback_frames_retained'] == 0 for row in record['calls'])
                    assert (record['calls'][2]['encoded_history_carrier_temporary_bytes'] == 0) == packed_receiver
            assert model._feat_map == [None, None]
            results.append(output)
    assert torch.equal(results[0][0], results[1][0])
    assert not torch.equal(results[0][1], results[1][1])
