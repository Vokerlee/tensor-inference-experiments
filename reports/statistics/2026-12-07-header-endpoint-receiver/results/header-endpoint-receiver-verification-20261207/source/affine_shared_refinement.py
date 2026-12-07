"""One current affine normalization with coarse and half-step queries.

The coarse query reproduces the existing divided zero-point8 contract. The
optional symmetric half-step query admits codes up to510 and bounded HIGH
coefficients +/-2. It is a different fine quantizer from independently scaled
symmetric9. A shared established round-to-odd carrier preserves both queries;
no additional receiving product selects precision. NumPy arrays are reference
storage, not a physical packing, fused observer or deployed hardware pipeline.
"""

from dataclasses import dataclass

import numpy as np

from post_affine_control import AffineEncoding
from producer_affine_quant import containing_steps
from quarter_lattice_source import encode, round_shift
from range_carry_precision import Selection
from winograd_precision_control import Encoding


@dataclass(frozen=True)
class RangeHeader:
    upper: np.ndarray
    negative_lower_normalized: np.ndarray


@dataclass(frozen=True)
class Prepared:
    coarse: AffineEncoding
    fine: Encoding
    selection: Selection
    carrier: np.ndarray
    statistics: dict
    header: RangeHeader


def prepare(values, *, threshold=4):
    if (
        not isinstance(values, np.ndarray)
        or values.dtype != np.float32
        or values.ndim != 3
        or min(values.shape) < 1
        or not 1 <= values.shape[-1] <= 256
        or values.shape[-1] % 8
        or not np.isfinite(values).all()
        or type(threshold) is not int
        or threshold != 4
    ):
        raise ValueError("finite FP32 plane/row/aligned K<=256 and degree4 required")
    lower = np.minimum(values.min(axis=-1), np.float32(0))
    upper = np.maximum(values.max(axis=-1), np.float32(0))
    span = upper.astype(np.float64) - lower.astype(np.float64)
    _, steps = containing_steps(span, 255, False)
    if np.any(steps < 2 * np.finfo(np.float32).tiny):
        raise ValueError("normal half-step required; retain the coarse fallback")
    negative_lower_normalized = -lower / steps
    zero = np.clip(np.rint(negative_lower_normalized), 0, 255).astype(np.int16)
    zero = np.where(span == 0, 128, zero).astype(np.int16)
    normalized = np.divide(values, steps[..., None])
    if np.abs(normalized).max() > 255:
        raise ValueError("normalization exceeds the declared query domain")
    carrier = encode(normalized, np.full(steps.shape, -1, np.int16), maximum=510)
    coarse_codes = (
        np.clip(round_shift(carrier, 3, maximum=510) + zero[..., None], 0, 255) - 128
    ).astype(np.int8)
    centers = (128 - zero).astype(np.int16)
    coarse = AffineEncoding(coarse_codes, steps, None, centers, "zero-point8")
    fine_codes = round_shift(carrier, 2, maximum=510).astype(np.int32)
    fine_steps = np.ldexp(steps, -1)
    fine = Encoding(fine_codes, fine_steps)
    high = (fine_codes + 128) // 256
    degree = np.count_nonzero(high, axis=-1)
    active = span > 0
    # Zero-HIGH refinements are legal and still pay their query/metadata work.
    refined = active & (degree <= threshold)
    codes = np.where(refined[..., None], fine_codes, coarse_codes).astype(np.int32)
    selected_centers = np.where(refined, 0, centers).astype(np.int16)
    selected_steps = np.where(refined, fine_steps, steps).astype(np.float32)
    selected_high = np.where(refined[..., None], high, 0)
    statistics = dict(
        threshold=threshold,
        source_rows=steps.size,
        active_rows=int(active.sum()),
        refined_rows=int(refined.sum()),
        selected_zero_high_rows=int((refined & (degree == 0)).sum()),
        rejected_degree_rows=int((active & ~refined).sum()),
        sparse_high_entries=int(np.count_nonzero(selected_high)),
        magnitude_two_high_entries=int(np.count_nonzero(np.abs(selected_high) == 2)),
        current_range_values=values.size,
        fp32_source_divisions=values.size,
        fp32_zero_point_divisions=steps.size,
        integer_query_values=2 * values.size,
        integer_coarse_offset_and_clip_values=values.size,
        normal_half_step_headers=steps.size,
        proposed_packed_carrier_bytes=steps.size * ((12 * values.shape[-1] + 7) // 8),
        actual_carrier_bytes=carrier.nbytes,
        normalized_fp32_reference_bytes=normalized.nbytes,
        candidate_code_reference_bytes=coarse_codes.nbytes + fine_codes.nbytes,
        maximum_selected_magnitude=int(np.abs(codes).max(initial=0)),
        maximum_selected_high_magnitude=int(np.abs(selected_high).max(initial=0)),
    )
    selection = Selection(
        codes,
        selected_steps,
        selected_centers,
        refined,
        active,
        degree.astype(np.uint16),
        statistics,
    )
    return Prepared(
        coarse,
        fine,
        selection,
        carrier,
        statistics,
        RangeHeader(upper, negative_lower_normalized),
    )
