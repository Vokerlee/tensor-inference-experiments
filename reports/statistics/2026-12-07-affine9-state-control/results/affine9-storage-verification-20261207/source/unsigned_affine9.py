"""Established current-range affine9 with U8 LOW and binary HIGH correction.

This is a strong uniform numerical baseline, not a new quantization identity.
Sparse HIGH rows use weight-row additions; dense HIGH rows use a second array
vector. The actual row zero point is corrected even when HIGH is nonzero.
Native U8xI8 support is a proposed hardware contract, not assumed deployment.
"""

import numpy as np

from post_affine_control import AffineEncoding
from producer_affine_quant import containing_steps


def encode(values):
    if (
        values.dtype != np.float32
        or values.ndim != 3
        or min(values.shape) < 1
        or not 1 <= values.shape[-1] <= 256
        or values.shape[-1] % 8
        or not np.isfinite(values).all()
    ):
        raise ValueError("finite FP32 plane/row/aligned K<=256 required")
    lower = np.minimum(values.min(-1), np.float32(0))
    upper = np.maximum(values.max(-1), np.float32(0))
    span = upper.astype(np.float64) - lower.astype(np.float64)
    _, steps = containing_steps(span, 511, False)
    zero = np.clip(np.rint(-lower / steps), 0, 511).astype(np.int16)
    zero = np.where(span == 0, 0, zero).astype(np.int16)
    codes = np.clip(
        np.rint(values / steps[..., None]) + zero[..., None], 0, 511
    ).astype(np.int32)
    return AffineEncoding(codes, steps, None, -zero, "zero-point9-unsigned")


def multiply(source, weights, *, threshold=4):
    codes, centers = source.codes, source.centers
    if (
        source.mode != "zero-point9-unsigned"
        or codes.dtype != np.int32
        or codes.ndim != 3
        or weights.dtype != np.int8
        or weights.ndim != 3
        or codes.shape[0] != weights.shape[0]
        or not 1 <= codes.shape[-1] == weights.shape[1] <= 256
        or not 1 <= weights.shape[-1] <= 128
        or np.any((codes < 0) | (codes > 511))
        or centers.dtype != np.int16
        or centers.shape != codes.shape[:-1]
        or np.any((centers < -511) | (centers > 0))
        or threshold != 4
    ):
        raise ValueError("affineU9 source and K256/N128 W8 bank required")
    low = (codes & 255).astype(np.uint8)
    high = (codes >> 8).astype(np.int8)
    integer = np.empty((*codes.shape[:2], weights.shape[-1]), np.int32)
    work = dict(
        threshold=threshold,
        matrix_low_vectors=0,
        matrix_high_vectors=0,
        sparse_correction_vectors=0,
        padded_vector_correction_steps=0,
        rhs_row_read_bytes=0,
        offset_correction_vectors=0,
        offset_padded_components=0,
        offset_once_per_context_sum_read_bytes=0,
        maximum_sparse_coefficient=0,
    )
    for p, w in enumerate(weights):
        active = bool(np.any(w))
        degree = np.count_nonzero(high[p], axis=-1)
        sparse = np.flatnonzero((degree > 0) & (degree <= threshold)) if active else []
        dense = np.flatnonzero(degree > threshold) if active else []
        # Bound255*128*256<2^23 ensures exact integer FP32 LOW dot.
        base = (low[p].astype(np.float32) @ w.astype(np.float32)).astype(np.int32)
        upper = np.zeros_like(base)
        if len(dense):
            upper[dense] = (
                high[p, dense].astype(np.float32) @ w.astype(np.float32)
            ).astype(np.int32)
        for row in sparse:
            upper[row] = w[high[p, row] != 0].sum(axis=0, dtype=np.int32)
        sums = w.sum(axis=0, dtype=np.int32)
        merged = base + 256 * upper + centers[p, :, None].astype(np.int32) * sums[None]
        expected = (codes[p].astype(np.int64) + centers[p, :, None]) @ w.astype(
            np.int64
        )
        np.testing.assert_array_equal(merged, expected)
        assert np.abs(merged).max(initial=0) < 2**24
        integer[p] = merged
        offsets = int(np.count_nonzero(centers[p])) if np.any(sums) else 0
        entries = int(degree[sparse].sum()) if len(sparse) else 0
        work["matrix_low_vectors"] += (
            int(np.any(low[p] != 0, axis=-1).sum()) if active else 0
        )
        work["matrix_high_vectors"] += len(dense)
        work["sparse_correction_vectors"] += len(sparse)
        work["padded_vector_correction_steps"] += entries
        work["rhs_row_read_bytes"] += 128 * entries
        work["offset_correction_vectors"] += offsets
        work["offset_padded_components"] += 128 * offsets
        work["offset_once_per_context_sum_read_bytes"] += 256 * bool(offsets)
        work["maximum_sparse_coefficient"] = max(
            work["maximum_sparse_coefficient"], int(bool(len(sparse)))
        )
    return integer.astype(np.float32) * source.steps[..., None], integer, work
