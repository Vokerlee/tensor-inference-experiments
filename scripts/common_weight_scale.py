"""Established shared weight scales applied after each three-tap K-block sum.

A general scale is applied once to the reconstructed block, in the same
place for direct and transformed paths. Moving it through rounded additions
would define a different numerical reference. This is a scale-format control,
not a new quantization method or a zero-cost hardware epilogue.
"""

from dataclasses import replace

import torch
import torch.nn.functional as functional

from block_scale_formats import scales
from exact_temporal_winograd import TemporalWeights
from hybrid_temporal import Weights as HybridWeights
from two_tap_temporal import Weights as FiveWeights
from zero_aware_temporal import direct_one


def encode(planes, *, limit=63, format='linear', block=256):
    if (planes.ndim != 3 or planes.shape[0] != 3 or min(planes.shape) < 1
            or not torch.isfinite(planes).all() or block not in (128, 256)):
        raise ValueError('finite three-tap weights and physical K required')
    padded = functional.pad(planes.float(), (0, 0, 0, (-planes.shape[1]) % block))
    grouped = padded.reshape(3, -1, block, planes.shape[-1])
    scale = scales(grouped.abs().amax((0, 2)), format, limit=limit)
    codes = (grouped / scale[None, :, None]).round().clamp(-limit, limit).to(torch.int8)
    exponents = torch.zeros_like(scale, dtype=torch.int32)
    return codes.reshape(padded.shape), exponents, scale


def slice_weights(weights, group):
    first, last = group * weights.block, (group + 1) * weights.block
    if isinstance(weights, HybridWeights):
        return HybridWeights(slice_weights(weights.full, group), slice_weights(weights.five, group))
    if isinstance(weights, TemporalWeights):
        return replace(weights, codes=weights.codes[:, first:last], exponents=weights.exponents[group:group + 1],
                       transformed=weights.transformed[:, first:last], eligible=weights.eligible[group:group + 1])
    if isinstance(weights, FiveWeights):
        return replace(weights, codes=weights.codes[:, first:last], exponents=weights.exponents[group:group + 1],
                       shared=weights.shared[first:last], eligible=weights.eligible[group:group + 1])
    raise ValueError('supported prepared three-tap weights required')


def slice_plan(plan, group):
    if len(plan) == 7:
        # Five-product plan: every tensor starts with [row, K-group].
        return tuple(item[:, group:group + 1] for item in plan)
    if len(plan) == 6:
        anchor, transformed, shifts, allowed, work, five = plan
        return (anchor[:, group:group + 1], transformed[:, :, group:group + 1],
                shifts[:, :, group:group + 1], allowed[:, group:group + 1],
                work[:, group:group + 1], slice_plan(five, group))
    raise ValueError('supported shared source plan required')


def merge_statistics(total, current):
    for key, value in current.items():
        if isinstance(value, dict):
            merge_statistics(total.setdefault(key, {}), value)
        elif isinstance(value, list):
            total.setdefault(key, []).extend(value)
        elif isinstance(value, int) and not isinstance(value, bool):
            total[key] = total.get(key, 0) + value
        else:
            raise ValueError(f'unsupported additive block statistic: {key}')


def validate_scales(weights, scale):
    expected = (weights.codes.shape[1] // weights.block, weights.codes.shape[-1])
    if (scale.shape != expected or scale.dtype != torch.float32 or scale.device != weights.codes.device
            or not torch.isfinite(scale).all() or (scale <= 0).any() or weights.exponents.ne(0).any()):
        raise ValueError('positive common FP32 block/output scales and unscaled integer weights required')


def evaluate(codes, exponents, weights, scale, evaluator, *, prepared_source=None, **arguments):
    if scale is None:
        options = dict(arguments)
        if prepared_source is not None:
            options['prepared_source'] = prepared_source
        return evaluator(codes, exponents, weights, **options)
    validate_scales(weights, scale)
    result, statistics = None, {'post_scale_scalar_multiplications': 0}
    for group in range(scale.shape[0]):
        first, last = group * weights.block, (group + 1) * weights.block
        options = dict(arguments)
        if prepared_source is not None:
            options['prepared_source'] = slice_plan(prepared_source, group)
        partial, current = evaluator(codes[:, :, first:last], exponents[:, :, group:group + 1],
                                     slice_weights(weights, group), **options)
        partial = partial * scale[group]
        result = partial if result is None else result + partial
        statistics['post_scale_scalar_multiplications'] += partial.numel()
        merge_statistics(statistics, current)
    return result, statistics


def single(codes, exponents, weights, scale):
    validate_scales(weights, scale)
    result, issued, multiplications = None, 0, 0
    for group in range(scale.shape[0]):
        first, last = group * weights.block, (group + 1) * weights.block
        partial, count = direct_one(codes[:, :, first:last], exponents[:, :, group:group + 1],
                                     slice_weights(weights, group))
        partial = partial * scale[group]
        result = partial if result is None else result + partial
        issued += count
        multiplications += partial.numel()
    return result, issued, multiplications
