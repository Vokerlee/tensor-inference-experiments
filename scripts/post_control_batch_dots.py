"""Direct INT8 oracle for established post-transform affine correction.

Integer correction precedes the source scale, then the weight scale. Padded
Torch arrays supply numerical batching, not a physical buffer/energy model.
"""

from dataclasses import dataclass

import numpy as np
import torch

from one_sided_post_precision import split256


@dataclass(frozen=True)
class Dot:
    integer: np.ndarray
    partial: np.ndarray
    work: dict


def direct(codes, weights):
    """Return exact signed-I8 products and the number of issued live rows."""
    if (
        codes.dtype != np.int8
        or weights.dtype != np.int8
        or codes.ndim != 2
        or weights.ndim != 2
        or not 1 <= codes.shape[1] == weights.shape[0] <= 256
        or not 1 <= weights.shape[1] <= 128
        or not len(codes)
    ):
        raise ValueError("nonempty I8 rows and K256/N128 weight panel required")
    active = bool(np.any(weights))
    live = np.any(codes != 0, axis=-1)
    indices = np.flatnonzero(live) if active else np.empty(0, np.int64)
    integer = np.zeros((len(codes), weights.shape[1]), np.int32)
    if len(indices):
        lhs = torch.zeros((len(indices), 256), dtype=torch.int8)
        rhs = torch.zeros((256, 128), dtype=torch.int8)
        lhs[:, : codes.shape[1]] = torch.from_numpy(codes[indices].copy())
        rhs[: len(weights), : weights.shape[1]] = torch.from_numpy(weights.copy())
        integer[indices] = torch._int_mm(lhs, rhs).numpy()[:, : weights.shape[1]]
    return integer, dict(
        low_vectors=len(indices),
        high_vectors=0,
        issued_vectors=len(indices),
        paired_merge_scalar_additions=0,
        merged_coordinate_vectors=len(codes),
        zero_coordinate_rows=int(np.count_nonzero(~live)),
        zero_weight_coordinate_rows=len(codes) if not active else 0,
        software_integer_matmul_calls=int(bool(len(indices))),
    )


@torch.inference_mode()
def affine(codes, centers, steps, weights, weight_steps, sums):
    """qW + c*sum(W), exactly in I32, then FP32 source/W scales.

    With symmetric |W|<=127 and K<=256, |sum(W)|<=32512 and the
    corrected integer is at most 8290560 in magnitude. Consequently an
    unscaled FP32 vector multiply/add is also exact; arbitrary per-element
    floating dequantization/accumulation is a different numerical contract.
    """
    rows = len(codes)
    if (
        centers.dtype != np.int16
        or centers.shape != (rows,)
        or np.any((centers < -127) | (centers > 128))
        or steps.dtype != np.float32
        or steps.shape != (rows,)
        or weight_steps.dtype != np.float32
        or weight_steps.shape != (weights.shape[-1],)
        or sums.dtype != np.int16
        or sums.shape != weight_steps.shape
        or np.any(np.abs(weights.astype(np.int16)) > 127)
        or not np.isfinite(steps).all()
        or not np.isfinite(weight_steps).all()
        or np.any(steps <= 0)
        or np.any(weight_steps <= 0)
    ):
        raise ValueError(
            "bounded affine centers/scales and prepared symmetric W8 sums required"
        )
    integer, work = direct(codes, weights)
    integer += centers[:, None].astype(np.int32) * sums[None].astype(np.int32)
    if np.abs(integer).max(initial=0) >= 2**23:
        raise ArithmeticError("affine correction exceeded its exact FP32 bound")
    partial = integer.astype(np.float32)
    np.multiply(partial, steps[:, None], out=partial)
    np.multiply(partial, weight_steps[None], out=partial)
    if not np.isfinite(partial).all():
        raise ArithmeticError("affine retirement exceeded finite FP32")
    corrected = int(np.count_nonzero(centers)) if np.any(sums) else 0
    work.update(
        correction_vectors=corrected,
        padded_correction_components=128 * corrected,
        uncached_weight_sum_read_bytes=256 * corrected,
        once_per_context_weight_sum_read_bytes=256 * bool(corrected),
    )
    return Dot(integer, partial, work)


@torch.inference_mode()
def sparse_refinement(codes, steps, weights, weight_steps, *, threshold=8):
    """One LOW array dot and a declared bound on W-row vector corrections."""
    if (
        codes.dtype != np.int32
        or codes.ndim != 2
        or np.any(np.abs(codes.astype(np.int64)) > 255)
        or type(threshold) is not int
        or threshold not in (1, 2, 4, 8)
        or steps.dtype != np.float32
        or steps.shape != codes.shape[:-1]
        or weight_steps.dtype != np.float32
        or weight_steps.shape != (weights.shape[-1],)
        or np.any(np.abs(weights.astype(np.int16)) > 127)
        or not np.isfinite(steps).all()
        or not np.isfinite(weight_steps).all()
        or np.any(steps <= 0)
        or np.any(weight_steps <= 0)
    ):
        raise ValueError(
            "bounded adaptive A9 codes, degree limit and positive scales required"
        )
    low, high = split256(codes)
    degree = np.count_nonzero(high, axis=-1)
    if np.any(degree > threshold):
        raise ValueError("adaptive refinement must satisfy its declared degree limit")
    integer, work = direct(low, weights)
    high_partial = np.zeros_like(integer)
    active = bool(np.any(weights))
    indices = np.flatnonzero(degree) if active else np.empty(0, np.int64)
    for row in indices:
        for position in np.flatnonzero(high[row]):
            high_partial[row] += np.int32(high[row, position]) * weights[
                position
            ].astype(np.int32)
    integer += np.int32(256) * high_partial
    partial = integer.astype(np.float32)
    np.multiply(partial, steps[:, None], out=partial)
    np.multiply(partial, weight_steps[None], out=partial)
    if not np.isfinite(partial).all():
        raise ArithmeticError("adaptive retirement exceeded finite FP32")
    entries = int(degree[indices].sum())
    work.update(
        sparse_correction_vectors=len(indices),
        padded_vector_correction_steps=entries,
        rhs_row_read_bytes=128 * entries,
    )
    return Dot(integer, partial, work)
