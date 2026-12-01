"""Model-specific residual-block adapter with encoded persistent history.

Normalization, activation, dropout and shortcut arithmetic retain their native
order. Only the two dense causal convolutions and their cache ownership are
replaced. Other graph consumers continue using their original tensor formats.
"""

from contextlib import contextmanager

import torch

from encoded_frame_history import EncodedFrameCache, FrameHistory
from packed_causal_frame import PackedFrame
from temporal_convolution import convolution


def cache_state(feature_cache, states):
    raw = {}
    for value in feature_cache or ():
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            raw[storage._cdata] = storage.nbytes()
    return {'unmodified_raw_cache_bytes_observed': sum(raw.values()),
            'encoded_history_bytes_retained': sum(state.retained_bytes() for state in states.values()),
            'encoded_history_slots_observed': sum(isinstance(value, FrameHistory) for value in feature_cache or ())}


@contextmanager
def changed_residuals(model, prepared, maximum_frames, record, *, convolution_options, retained_bits=8, packed_receiver=False, plain_int8=False):
    blocks = {name: block for name, block in model.decoder.named_modules()
              if type(block).__name__ == 'WanResidualBlock'
              and all(f'{name}.conv{index}' in prepared for index in (1, 2))}
    if not blocks:
        raise ValueError('native Wan residual blocks with both prepared dense convolutions required')
    originals = {name: block.forward for name, block in blocks.items()}
    names = [f'{name}.conv{index}' for name in blocks for index in (1, 2)]
    states = {name: EncodedFrameCache(maximum_frames[name],
                                     maximum_group=convolution_options['producer_maximum_group'],
                                     pixel_batch=convolution_options.get('producer_pixel_batch', 4096),
                                     retained_bits=retained_bits, packed_receiver=packed_receiver, plain_int8=plain_int8) for name in names}

    def apply(name, layer, values, feature_cache, feature_index):
        index = feature_index[0] if feature_cache is not None else None
        history = feature_cache[index] if index is not None else None
        state = states[name]
        view = state.begin(values, history)
        try:
            result, stats = convolution(view, prepared[name], layer.bias, **convolution_options)
            following = state.commit()
        except Exception:
            state.abort()
            raise
        if feature_cache is not None:
            feature_cache[index] = following
            feature_index[0] += 1
        cache_shape = None if history is None else [values.shape[0], values.shape[1], len(history.frames), *values.shape[3:]]
        if retained_bits != 8 or plain_int8:
            frames = following.frames
            stats.update(encoded_cache_packed_frames_retained=sum(isinstance(frame, PackedFrame) for frame in frames),
                         encoded_cache_source9_fallback_frames_retained=sum(not isinstance(frame, PackedFrame) for frame in frames))
        record['calls'].append({'layer': name, 'input_shape': list(values.shape), 'cache_shape': cache_shape,
                                'output_shape': list(result.shape), **stats,
                                **cache_state(feature_cache, states)})
        return result

    def replacement(name, block):
        def forward(values, feat_cache=None, feat_idx=None):
            feature_index = [0] if feat_idx is None else feat_idx
            shortcut = block.conv_shortcut(values)
            values = block.nonlinearity(block.norm1(values))
            values = apply(f'{name}.conv1', block.conv1, values, feat_cache, feature_index)
            values = block.dropout(block.nonlinearity(block.norm2(values)))
            values = apply(f'{name}.conv2', block.conv2, values, feat_cache, feature_index)
            return values + shortcut
        return forward

    try:
        for name, block in blocks.items():
            block.forward = replacement(name, block)
        yield states
    finally:
        for name, block in blocks.items():
            block.forward = originals[name]
        model.clear_cache()
        for state in states.values():
            if state.pending is not None:
                state.abort()
            state.clear()
