"""Conservative affine ranges using explicit FP32-only source arithmetic.

Positive endpoint products are padded upward before adding; this avoids an
FP32 span overflow for finite opposite endpoints. One rounded reciprocal per
row is decremented toward zero, then normalization uses FP32 multiplication.
This changes the reference divider grid. It is not a synthesized observer or a
new quantization claim; unsupported scales require an explicit fallback.
"""

from dataclasses import dataclass

import numpy as np

from post_affine_control import AffineEncoding

# RNE(1/255), RNE(1/511), each incremented one ULP; prepared constants.
UPWARD_FACTORS = np.array([0x3B808082, 0x3B004021], np.uint32).view(np.float32)


@dataclass(frozen=True)
class Scales:
    steps: np.ndarray
    reciprocals: np.ndarray
    supported: np.ndarray


def containing(lower, upper, bits):
    if (
        bits not in (8, 9)
        or lower.dtype != np.float32
        or upper.dtype != np.float32
        or lower.shape != upper.shape
        or not np.isfinite(lower).all()
        or not np.isfinite(upper).all()
        or np.any(lower > 0)
        or np.any(upper < 0)
    ):
        raise ValueError("finite zero-containing FP32 extrema and8/9bits required")
    constant = UPWARD_FACTORS[bits - 8]
    zero = (lower == 0) & (upper == 0)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):

        def scaled(endpoint):
            value = np.multiply(endpoint, constant, dtype=np.float32)
            return np.where(
                endpoint == 0, np.float32(0), np.nextafter(value, np.float32(np.inf))
            )

        total = np.add(scaled(upper), scaled(-lower), dtype=np.float32)
        steps = np.where(zero, np.float32(1), np.nextafter(total, np.float32(np.inf)))
        reciprocals = np.nextafter(
            np.divide(np.ones(steps.shape, np.float32), steps), np.float32(0)
        )
        reciprocals = np.where(zero, np.float32(1), reciprocals)
    tiny = np.finfo(np.float32).tiny
    supported = (
        np.isfinite(steps)
        & np.isfinite(reciprocals)
        & (steps >= tiny)
        & (reciprocals >= tiny)
    )
    return Scales(steps, reciprocals, supported)


def encode(values, *, bits):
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
    scales = containing(lower, upper, bits)
    if not scales.supported.all():
        raise ValueError("unsupported FP32 scale/reciprocal rows; retain a fallback")
    limit = (1 << bits) - 1
    zero = np.clip(np.rint(-lower * scales.reciprocals), 0, limit).astype(np.int16)
    zero_rows = (lower == 0) & (upper == 0)
    if bits == 8:
        zero = np.where(zero_rows, 128, zero).astype(np.int16)
    codes = np.clip(
        np.rint(values * scales.reciprocals[..., None]) + zero[..., None], 0, limit
    )
    if bits == 8:
        source = AffineEncoding(
            (codes.astype(np.int16) - 128).astype(np.int8),
            scales.steps,
            None,
            (128 - zero).astype(np.int16),
            "zero-point8",
        )
    else:
        source = AffineEncoding(
            codes.astype(np.int32), scales.steps, None, -zero, "zero-point9-unsigned"
        )
    return source, dict(
        rows=scales.steps.size,
        observed_values=values.size,
        fp32_endpoint_constant_multiplies=2 * scales.steps.size,
        fp32_endpoint_sum_adds=scales.steps.size,
        upward_scale_steps_upper=3 * scales.steps.size,
        rounded_fp32_reciprocals=scales.steps.size,
        downward_reciprocal_steps_upper=scales.steps.size,
        fp32_normalization_multiplies=values.size,
        fp32_zero_point_multiplies=scales.steps.size,
        runtime_fp64_operations=0,
        per_value_divisions=0,
        unsupported_rows=0,
        observer_buffering_ports_and_energy_not_implemented=True,
    )
