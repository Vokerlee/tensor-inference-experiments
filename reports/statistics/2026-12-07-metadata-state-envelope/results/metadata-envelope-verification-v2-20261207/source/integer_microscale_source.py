"""Live POT-anchored integer microscaling, an established format-family variant.

Current K256 maximum chooses beta=2**E >= max/120. Current G32 maxima choose
integer factors1..10; E2M1 doubled codes times those factors fit signed8.
Exact threshold comparisons avoid division-based double rounding. CPU float64
normalization is a semantic oracle, not proposed hardware float64 arithmetic.
"""

import numpy as np

from lowbit_extension import Encoding


POLICY = "integer-fp4-m10"
CEIL_POLICY = "integer-fp4-m10-ceil"
LEVELS = np.array([0, 1, 2, 3, 4, 6, 8, 12], np.int16)
CUTS = np.array([0.5, 1.5, 2.5, 3.5, 5, 7, 10], np.float64)
DECODE = (
    np.arange(1, 11, dtype=np.int16)[:, None]
    * np.concatenate((LEVELS, -LEVELS))[None, :]
).astype(np.int8)
DECODE.flags.writeable = False


def base_exponents(maximum):
    """Smallest binary base containing a current group within magnitude120."""
    maximum = np.asarray(maximum, dtype=np.float64)
    fraction, binary_exponent = np.frexp(maximum)
    exponent = np.where(fraction <= 0.9375, binary_exponent - 7, binary_exponent - 6)
    exponent = np.where(maximum > 0, exponent, 0).astype(np.int16)
    if np.any((maximum > 0) & ((exponent < -125) | (exponent > 120))):
        raise ValueError(
            "integer microscale reference requires its declared normal FP32 grid domain"
        )
    return exponent


def source_inventory(x, codes, factors, source_active, clipped):
    """Common geometry/format counters; both direct and shared encoders use it."""
    rows, width = x.shape
    groups = source_active.shape[1]
    valid = (
        np.arange(8)[None, :] * 32
        < np.minimum(256, width - np.arange(groups) * 256)[:, None]
    )
    selected_factors = factors[:, valid]
    valid_microgroups = int(valid.sum()) * rows
    zero_microgroups = int(
        np.count_nonzero(
            np.all(codes.reshape(rows, groups, 8, 32) == 0, axis=-1)[:, valid]
        )
    )
    layout = sum(
        rows
        * (
            (4 * min(256, width - 256 * g) + 7) // 8
            + (4 * ((min(256, width - 256 * g) + 31) // 32) + 7) // 8
            + 2
        )
        for g in range(groups)
    )
    counts = dict(
        source_values=x.size,
        range_values=x.size,
        source_groups=source_active.size,
        active_groups=int(source_active.sum()),
        fine_groups=int(source_active.sum()),
        fine_encoder_values=x.size,
        coarse_encoder_values=0,
        total_encoder_values=x.size,
        valid_microgroups=valid_microgroups,
        zero_microgroups=zero_microgroups,
        source_threshold_comparisons=3 * x.size,
        reference_padded_threshold_comparisons=3 * codes.size,
        microfactor_comparisons=4 * valid_microgroups,
        reference_padded_microfactor_comparisons=4 * factors.size,
        decoder_lookups=x.size,
        source_pot_bases=source_active.size,
        diagnostic_microgroups_with_clipped_extrema=int(
            np.count_nonzero(clipped[:, valid])
        ),
        proposed_source_layout_bytes=layout,
        virtual_sign_positions=0,
        virtual_sign_product_opportunities=0,
        **{
            f"microfactor_{m}_groups": int(np.count_nonzero(selected_factors == m))
            for m in range(1, 11)
        },
    )
    return counts


def encode(values, *, outputs, policy):
    if policy not in (POLICY, CEIL_POLICY):
        from microscale_source import encode as baseline_encode

        return baseline_encode(values, outputs=outputs, policy=policy)
    x = np.asarray(values)
    if (
        x.dtype != np.float32
        or x.ndim != 2
        or min(x.shape) < 1
        or not np.isfinite(x).all()
        or type(outputs) is not int
        or outputs < 1
    ):
        raise ValueError("finite FP32 rows and full output width required")
    rows, width = x.shape
    cells = np.pad(x, ((0, 0), (0, (-width) % 256))).reshape(rows, -1, 8, 32)
    maximum = np.max(np.abs(cells.astype(np.float64)), axis=-1)
    whole_maximum = maximum.max(axis=-1)
    exponent = base_exponents(whole_maximum)
    normalized_max = np.ldexp(maximum, -exponent[..., None])
    lower = np.ones(maximum.shape, np.int8)
    upper = np.full(maximum.shape, 10, np.int8)
    for _ in range(4):
        middle = (lower + upper) // 2
        boundary = 12 * middle.astype(np.int16)
        if policy == POLICY:
            boundary += 6
        right = normalized_max > boundary
        if policy == POLICY:
            right |= (normalized_max == boundary) & ((middle & 1) != 0)
        lower = np.where(right, middle + 1, lower).astype(np.int8)
        upper = np.where(right, upper, middle).astype(np.int8)
    factors = lower
    if policy == CEIL_POLICY:
        assert np.all(normalized_max <= 12 * factors.astype(np.int16))

    normalized = np.ldexp(np.abs(cells.astype(np.float64)), -exponent[..., None, None])
    lower = np.zeros(cells.shape, np.int8)
    upper = np.full(cells.shape, 7, np.int8)
    for _ in range(3):
        middle = (lower + upper) // 2
        threshold = factors[..., None] * CUTS[middle]
        right = (normalized > threshold) | (
            (normalized == threshold) & ((middle & 1) != 0)
        )
        lower = np.where(right, middle + 1, lower).astype(np.int8)
        upper = np.where(right, upper, middle).astype(np.int8)
    raw = lower + (cells < 0).astype(np.int8) * 8
    codes = DECODE[factors[..., None] - 1, raw].reshape(rows, -1, 256)
    assert np.max(np.abs(codes.astype(np.int16))) <= 120
    source_active = whole_maximum > 0
    counts = source_inventory(
        x,
        codes,
        factors,
        source_active,
        normalized_max > 12 * factors.astype(np.int16),
    )
    return Encoding(codes, exponent, source_active, counts)
