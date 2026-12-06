"""One direct LOW array dot with exact mixed sparse/offset integer retirement.

Reuses the existing range/carry selector's codes. No receiving product selects
precision; source and W scales apply only after all integer corrections merge.
"""

import numpy as np
import torch

from one_sided_post_precision import split256
from post_control_batch_dots import Dot, direct


@torch.inference_mode()
def products(codes, centers, steps, weights, weight_steps, sums, *, threshold):
    if (
        codes.dtype != np.int32
        or codes.ndim != 2
        or np.any(np.abs(codes.astype(np.int64)) > 255)
        or centers.dtype != np.int16
        or centers.shape != codes.shape[:-1]
        or np.any((centers < -127) | (centers > 128))
        or steps.dtype != np.float32
        or steps.shape != centers.shape
        or weight_steps.dtype != np.float32
        or weight_steps.shape != (weights.shape[-1],)
        or sums.dtype != np.int16
        or sums.shape != weight_steps.shape
        or np.any(np.abs(weights.astype(np.int16)) > 127)
        or threshold not in (1, 2, 4, 8)
        or not np.isfinite(steps).all()
        or not np.isfinite(weight_steps).all()
        or np.any(steps <= 0)
        or np.any(weight_steps <= 0)
    ):
        raise ValueError(
            "bounded mixed source codes/centers/scales and W8 bank required"
        )
    low, high = split256(codes)
    degree = np.count_nonzero(high, axis=-1)
    if (
        np.any(degree > threshold)
        or np.any((degree > 0) & (centers != 0))
        or np.any(np.abs(codes + centers[:, None].astype(np.int32)) > 255)
    ):
        raise ValueError("exclusive bounded sparse or affine row correction required")
    integer, work = direct(low, weights)
    integer += centers[:, None].astype(np.int32) * sums[None].astype(np.int32)
    active = bool(np.any(weights))
    indices = np.flatnonzero(degree) if active else np.empty(0, np.int64)
    for row in indices:
        correction = np.zeros(weights.shape[-1], np.int32)
        for position in np.flatnonzero(high[row]):
            correction += np.int32(high[row, position]) * weights[position].astype(
                np.int32
            )
        integer[row] += np.int32(256) * correction
    if np.abs(integer).max(initial=0) >= 2**23:
        raise ArithmeticError("mixed product exceeded exact FP32 integer bound")
    partial = integer.astype(np.float32)
    np.multiply(partial, steps[:, None], out=partial)
    np.multiply(partial, weight_steps[None], out=partial)
    if not np.isfinite(partial).all():
        raise ArithmeticError("mixed retirement exceeded finite FP32")
    offsets = int(np.count_nonzero(centers)) if np.any(sums) else 0
    entries = int(degree[indices].sum())
    work.update(
        offset_correction_vectors=offsets,
        offset_padded_components=128 * offsets,
        offset_uncached_sum_read_bytes=256 * offsets,
        offset_once_per_context_sum_read_bytes=256 * bool(offsets),
        sparse_correction_vectors=len(indices),
        padded_vector_correction_steps=entries,
        rhs_row_read_bytes=128 * entries,
    )
    return Dot(integer, partial, work)
