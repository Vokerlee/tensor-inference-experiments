"""Signed-byte LOW with sparse HIGH AND affine offset, merged before scaling.

This is a numerical reference for a proposed fixed-K256/N128 receiver, not
deployed hardware. Extra dense INT64 checks are offline validation and never
source-policy decisions. Weight sums may be prepared offline and held locally.
"""

import numpy as np

from endpoint_affine_refinement import Selected
from fp32_integer_retirement import merge as fp32_merge


def multiply(source, weights, *, retirement="int32"):
    if retirement not in ("int32", "fp32"):
        raise ValueError("int32 reference or bounded fp32 retirement required")
    if not isinstance(source, Selected):
        raise ValueError("an endpoint source selection is required")
    low, high, centers, steps = source.low, source.high, source.centers, source.steps
    if (
        low.dtype != np.int8
        or low.ndim != 3
        or min(low.shape) < 1
        or not 1 <= low.shape[1] <= 128
        or not 1 <= low.shape[2] <= 256
        or high.dtype != np.int8
        or high.shape != low.shape
        or centers.dtype != np.int16
        or centers.shape != low.shape[:-1]
        or steps.dtype != np.float32
        or steps.shape != centers.shape
        or not np.isfinite(steps).all()
        or np.any(steps < np.finfo(np.float32).tiny)
        or np.abs(high.astype(np.int16)).max(initial=0) > 2
        or np.abs(centers.astype(np.int32)).max(initial=0) > 383
        or np.count_nonzero(high, axis=-1).max(initial=0) > 4
        or weights.dtype != np.int8
        or weights.ndim != 3
        or weights.shape[:2] != (low.shape[0], low.shape[2])
        or not 1 <= weights.shape[2] <= 128
    ):
        raise ValueError(
            "normal-scale signed LOW, degree4 HIGH and K256/N128 W8 required"
        )
    full = source.full_codes()
    if np.abs(full).max(initial=0) > 510:
        raise ValueError("the bounded shared-query integer domain was exceeded")
    result = np.empty((*low.shape[:2], weights.shape[-1]), np.int32)
    retired_fp32 = np.empty(result.shape, np.float32) if retirement == "fp32" else None
    work = dict(
        matrix_low_vectors=0,
        matrix_high_vectors=0,
        sparse_correction_vectors=0,
        padded_vector_correction_steps=0,
        rhs_row_read_bytes=0,
        offset_correction_vectors=0,
        offset_padded_components=0,
        offset_nonzero_sumw_components=0,
        offset_once_per_context_sum_read_bytes=0,
        coexisting_offset_high_vectors=0,
        maximum_sparse_coefficient=0,
        maximum_center_magnitude=0,
    )
    for p, w in enumerate(weights):
        active = bool(np.any(w))
        base_port = low[p].astype(np.float32) @ w.astype(np.float32)
        base = base_port if retirement == "fp32" else base_port.astype(np.int32)
        # SUMW is weight-only preparation, not a live I32 output-port demand.
        sums = w.sum(axis=0, dtype=np.int32)
        correction = np.zeros_like(base)
        degree = np.count_nonzero(high[p], axis=-1)
        sparse_rows = np.flatnonzero(degree) if active else []
        for row in sparse_rows:
            positions = np.flatnonzero(high[p, row])
            dtype = np.float32 if retirement == "fp32" else np.int32
            correction[row] = (
                high[p, row, positions, None].astype(dtype) * w[positions].astype(dtype)
            ).sum(axis=0, dtype=dtype)
        if retirement == "fp32":
            merged = fp32_merge(base, correction, centers[p], sums.astype(np.float32))
            retired_fp32[p] = merged
        else:
            merged = (
                base
                + 256 * correction
                + centers[p, :, None].astype(np.int32) * sums[None]
            )
        expected = full[p].astype(np.int64) @ w.astype(np.int64)
        np.testing.assert_array_equal(merged, expected)
        assert np.abs(merged).max(initial=0) < 2**24
        # Integer conversion in the FP32 variant is an OFFLINE hash/oracle
        # diagnostic. The live source scale consumes retired_fp32 directly.
        result[p] = merged
        offset = (centers[p] != 0) & bool(np.any(sums))
        offsets = int(offset.sum())
        entries = int(degree[sparse_rows].sum()) if len(sparse_rows) else 0
        work["matrix_low_vectors"] += (
            int(np.any(low[p] != 0, axis=-1).sum()) if active else 0
        )
        work["sparse_correction_vectors"] += len(sparse_rows)
        work["padded_vector_correction_steps"] += entries
        work["rhs_row_read_bytes"] += 128 * entries
        work["offset_correction_vectors"] += offsets
        work["offset_padded_components"] += 128 * offsets
        work["offset_nonzero_sumw_components"] += int(np.count_nonzero(sums)) * offsets
        work["offset_once_per_context_sum_read_bytes"] += 256 * bool(offsets)
        work["coexisting_offset_high_vectors"] += (
            int(np.count_nonzero(offset & (degree > 0))) if active else 0
        )
        work["maximum_sparse_coefficient"] = max(
            work["maximum_sparse_coefficient"],
            int(np.abs(high[p, sparse_rows]).max(initial=0)) if len(sparse_rows) else 0,
        )
        work["maximum_center_magnitude"] = max(
            work["maximum_center_magnitude"],
            int(np.abs(centers[p, offset]).max(initial=0)),
        )
    retired = retired_fp32 if retirement == "fp32" else result.astype(np.float32)
    return retired * steps[..., None], result, work
