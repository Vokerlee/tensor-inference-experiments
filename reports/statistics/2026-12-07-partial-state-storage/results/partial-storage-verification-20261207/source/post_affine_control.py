"""Established current-range affine8 controls after the original FP32 transform.

Free FP32 offsets reuse the producer encoder. Integer zero points instead use
zero-containing ranges and merge the integer offset before source scaling.
Their rounding/constant contracts and retirement orders are intentionally distinct.
"""

from dataclasses import dataclass

import numpy as np

from one_sided_post_precision import full_signed_dot
from producer_affine_quant import containing_steps, encode as producer_encode


@dataclass(frozen=True)
class AffineEncoding:
    codes: np.ndarray
    steps: np.ndarray
    offsets: np.ndarray | None
    centers: np.ndarray | None
    mode: str

    def reconstructed(self):
        if self.centers is not None:
            return (
                self.codes.astype(np.float64) + self.centers[..., None]
            ) * self.steps[..., None]
        return (
            self.codes.astype(np.float64) * self.steps[..., None]
            + self.offsets[..., None]
        )


def encode(values, *, mode):
    if (
        values.dtype != np.float32
        or values.ndim != 3
        or min(values.shape) < 1
        or not 1 <= values.shape[-1] <= 256
        or values.shape[-1] % 8
        or not np.isfinite(values).all()
        or mode not in ("free-offset8", "zero-point8")
    ):
        raise ValueError(
            "finite plane/row/K FP32 values with byte-aligned K<=256 required"
        )
    shape = values.shape[:-1]
    if mode == "free-offset8":
        packed = producer_encode(
            values.reshape(-1, values.shape[-1]),
            bits=8,
            cell=256,
            reduction=256,
            binary=False,
        )
        return AffineEncoding(
            packed.codes().reshape(values.shape),
            packed.steps().reshape(shape),
            packed.offsets.reshape(shape),
            None,
            mode,
        )
    lower = np.minimum(values.min(axis=-1), np.float32(0))
    upper = np.maximum(values.max(axis=-1), np.float32(0))
    span = upper.astype(np.float64) - lower.astype(np.float64)
    _, steps = containing_steps(span, 255, False)
    zero_point = np.clip(np.rint(-lower / steps), 0, 255).astype(np.int16)
    # A degenerate all-zero range should not create a dense -128 row and a
    # matching offset operation simply to reconstruct zero.
    zero_point = np.where(span == 0, 128, zero_point).astype(np.int16)
    unsigned = np.clip(
        np.rint(values / steps[..., None]) + zero_point[..., None], 0, 255
    )
    return AffineEncoding(
        (unsigned.astype(np.int16) - 128).astype(np.int8),
        steps,
        None,
        (128 - zero_point).astype(np.int16),
        mode,
    )


def weight_sums(weights):
    if (
        weights.dtype != np.int8
        or weights.ndim != 3
        or min(weights.shape) < 1
        or weights.shape[1] > 256
    ):
        raise ValueError("plane/K/N W8 tensor with K<=256 required")
    sums = weights.sum(axis=1, dtype=np.int32)
    assert sums.min() >= -32768 and sums.max() <= 32767
    return sums.astype(np.int16)


def multiply(source, weights):
    if (
        source.codes.shape[0] != weights.shape[0]
        or source.codes.shape[-1] != weights.shape[1]
    ):
        raise ValueError("matching affine source and W8 reduction required")
    sums = weight_sums(weights)
    output = np.zeros((*source.codes.shape[:2], weights.shape[-1]), np.float32)
    integer = np.zeros(output.shape, np.int32)
    wide = np.zeros_like(integer) if source.centers is not None else None
    metadata_rows = int(np.prod(source.steps.shape))
    counts = dict(
        matrix_vectors=0,
        correction_vectors=0,
        padded_correction_components=0,
        source_header_bytes=metadata_rows * (6 if source.centers is not None else 8),
        compact_source_header_logical_bytes=metadata_rows
        * (5 if source.centers is not None else 8),
        prepared_weight_sum_logical_bytes=sums.nbytes,
        prepared_weight_sum_padded_bytes=0,
        uncached_weight_sum_read_bytes=0,
        once_per_context_weight_sum_read_bytes=0,
    )
    for plane in range(weights.shape[0]):
        active_low = np.any(source.codes[plane] != 0, axis=-1)
        parameter = (
            source.centers[plane]
            if source.centers is not None
            else source.offsets[plane]
        )
        for start in range(0, weights.shape[-1], 128):
            w = weights[plane, :, start : start + 128]
            assert np.any(w)
            integer[plane, :, start : start + w.shape[1]] = full_signed_dot(
                source.codes[plane], w
            )
            dot = integer[plane, :, start : start + w.shape[1]]
            column_sum = sums[plane, start : start + w.shape[1]]
            correction_rows = (
                int(np.count_nonzero(parameter)) if np.any(column_sum) else 0
            )
            counts["matrix_vectors"] += int(active_low.sum())
            counts["correction_vectors"] += correction_rows
            counts["padded_correction_components"] += 128 * correction_rows
            counts["prepared_weight_sum_padded_bytes"] += 256
            counts["uncached_weight_sum_read_bytes"] += 256 * correction_rows
            counts["once_per_context_weight_sum_read_bytes"] += 256 * bool(
                correction_rows
            )
            if source.centers is not None:
                merged = dot.astype(np.int64) + source.centers[plane, :, None].astype(
                    np.int64
                ) * column_sum[None].astype(np.int64)
                assert np.abs(merged).max(initial=0) < 2**24
                wide[plane, :, start : start + w.shape[1]] = merged.astype(np.int32)
                part = merged.astype(np.float32) * source.steps[plane, :, None]
            else:
                part = dot.astype(np.float32) * source.steps[plane, :, None]
                correction = (
                    column_sum[None].astype(np.float32) * source.offsets[plane, :, None]
                )
                part = part + correction
            output[plane, :, start : start + w.shape[1]] = part
    # Offline oracles do not take part in the proposed runtime choice.
    oracle = (source.codes.astype(np.float64) @ weights.astype(np.float64)).astype(
        np.int32
    )
    np.testing.assert_array_equal(integer, oracle)
    if wide is not None:
        full_codes = source.codes.astype(np.int32) + source.centers[..., None].astype(
            np.int32
        )
        expected = (full_codes.astype(np.float64) @ weights.astype(np.float64)).astype(
            np.int32
        )
        np.testing.assert_array_equal(wide, expected)
    return output, integer, wide, sums, counts
