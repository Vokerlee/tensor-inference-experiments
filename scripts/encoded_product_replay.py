"""Independent NumPy replay of bounded integer dots and ordered FP32 scales.

No Torch, producer implementation, quantizer or target-device model is imported.
Encoded operands are inherited. Mathematical integer exactness does not certify
arbitrary hardware arithmetic; the stored result must still be compared.
"""

from math import ceil

import numpy as np


def validate(codes, scales, weight_codes, weight_scales):
    arrays = (codes, scales, weight_codes, weight_scales)
    if (
        any(not isinstance(value, np.ndarray) for value in arrays)
        or codes.ndim != 4
        or min(codes.shape) < 1
        or codes.shape[-1] not in (128, 256)
        or weight_codes.ndim != 3
        or weight_codes.shape[-1] < 1
    ):
        raise ValueError(
            "nonempty encoded [planes,rows,groups,K128/256] and weight arrays required"
        )
    planes, rows, groups, block = codes.shape
    outputs = weight_codes.shape[-1]
    if (
        codes.dtype != np.int8
        or weight_codes.dtype != np.int8
        or weight_codes.shape != (planes, groups * block, outputs)
        or scales.shape != (planes, rows, groups)
        or weight_scales.shape != (planes, groups, outputs)
        or scales.dtype != np.float32
        or weight_scales.dtype != np.float32
        or (np.abs(codes.astype(np.int16)) > 127).any()
        or (np.abs(weight_codes.astype(np.int16)) > 127).any()
        or any(
            not np.isfinite(value).all() or (value <= 0).any()
            for value in (scales, weight_scales)
        )
    ):
        raise ValueError(
            "matching symmetric INT8 codes and positive finite FP32 scales required"
        )
    return planes, rows, groups, block, outputs


def partials(codes, scales, weight_codes, weight_scales):
    """Yield K-major/N128-panel FP32 contributions; two scale operations are ordered."""
    dimensions = validate(codes, scales, weight_codes, weight_scales)
    yield from _partials(codes, scales, weight_codes, weight_scales, dimensions)


def _partials(codes, scales, weight_codes, weight_scales, dimensions):
    _, _, groups, block, outputs = dimensions
    for group in range(groups):
        left = codes[:, :, group].astype(np.int32)
        for first in range(0, outputs, 128):
            end = min(first + 128, outputs)
            right = weight_codes[
                :, group * block : (group + 1) * block, first:end
            ].astype(np.int32)
            integer = left @ right
            if (np.abs(integer) > block * 127**2).any():
                raise ValueError("bounded integer dot exceeded its declared range")
            with np.errstate(over="ignore", invalid="ignore"):
                value = integer.astype(np.float32) * scales[:, :, group, None]
                value = value * weight_scales[:, group, None, first:end]
            if not np.isfinite(value).all():
                raise ValueError("nonfinite FP32 dequantized contribution")
            yield group, first, end, value, integer.size


def replay(codes, scales, weight_codes, weight_scales):
    """Return ordered FP32 K sum and explicit logical/padded issue counters."""
    planes, rows, groups, block, outputs = validate(
        codes, scales, weight_codes, weight_scales
    )
    result = np.empty((planes, rows, outputs), np.float32)
    dots = 0
    for group, first, end, value, count in _partials(
        codes,
        scales,
        weight_codes,
        weight_scales,
        (planes, rows, groups, block, outputs),
    ):
        with np.errstate(over="ignore", invalid="ignore"):
            if group == 0:
                result[:, :, first:end] = value
            else:
                result[:, :, first:end] += value
        dots += count
    if not np.isfinite(result).all():
        raise ValueError("nonfinite ordered FP32 K sum")
    lhs = np.any(codes != 0, axis=-1)
    padded = np.pad(weight_codes, ((0, 0), (0, 0), (0, (-outputs) % 128)))
    rhs = padded.reshape(planes, groups, block, ceil(outputs / 128), 128).any(2).any(-1)
    conditional = int((lhs[..., None] & rhs[:, None]).sum())
    counters = dict(
        integer_dot_values=dots,
        activation_groups=planes * rows * groups,
        integer_partial_vectors=planes * rows * groups * ceil(outputs / 128),
        conditional_zero_gated_vectors=conditional,
        output_dequant_scalar_multiplications=2 * planes * rows * groups * outputs,
    )
    return result, counters, lhs, rhs
