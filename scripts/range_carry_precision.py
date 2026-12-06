"""Current-range zero-point8 or bounded sparse symmetric9 refinement.

Reference preparation materializes both encodings. The separately counted lazy
schedule rejects low-gain rows before fine encoding and re-encodes rejected
carry candidates at coarse precision. No receiver product selects a mode.
"""

from dataclasses import dataclass

import numpy as np

from activation_high_correction import multiply as corrected_dot
from post_affine_control import weight_sums


THRESHOLDS = (1, 2, 4, 8)
GAINS = (1.0, 1.25, 1.5, 1.75)


@dataclass(frozen=True)
class Selection:
    codes: np.ndarray
    steps: np.ndarray
    centers: np.ndarray
    refined: np.ndarray
    gain_eligible: np.ndarray
    fine_degree: np.ndarray
    statistics: dict


def select(values, coarse, fine, *, threshold, gain):
    if threshold not in THRESHOLDS or gain not in GAINS:
        raise ValueError("a declared global carry and gain threshold required")
    if (
        values.dtype != np.float32
        or values.ndim != 3
        or min(values.shape) < 1
        or not 1 <= values.shape[-1] <= 256
        or not np.isfinite(values).all()
        or coarse.mode != "zero-point8"
        or coarse.codes.dtype != np.int8
        or coarse.centers is None
        or coarse.centers.dtype != np.int16
        or fine.codes.dtype != np.int32
        or fine.codes.shape != coarse.codes.shape
        or values.shape != fine.codes.shape
        or coarse.steps.shape != values.shape[:-1]
        or fine.steps.shape != values.shape[:-1]
        or coarse.centers.shape != values.shape[:-1]
        or np.abs(fine.codes.astype(np.int64)).max(initial=0) > 255
    ):
        raise ValueError(
            "matched FP32 source, zero-point8 and symmetric9 encodings required"
        )
    for steps in (coarse.steps, fine.steps):
        if (
            steps.dtype != np.float32
            or not np.isfinite(steps).all()
            or np.any(steps <= 0)
        ):
            raise ValueError("positive finite FP32 scales required")
    # These are values already produced by the range observer; this NumPy
    # reference does not implement a fused streaming observer/encoder.
    active = (values.min(-1) < 0) | (values.max(-1) > 0)
    gate = active & (
        coarse.steps >= np.multiply(fine.steps, np.float32(gain), dtype=np.float32)
    )
    high = (fine.codes + 128) // 256
    degree = np.count_nonzero(high, axis=-1)
    refined = gate & (degree > 0) & (degree <= threshold)
    codes = np.where(refined[..., None], fine.codes, coarse.codes).astype(np.int32)
    centers = np.where(refined, 0, coarse.centers).astype(np.int16)
    steps = np.where(refined, fine.steps, coarse.steps).astype(np.float32)
    k = values.shape[-1]
    entries = int(degree[refined].sum())
    fine_visits = k * int(gate.sum())
    coarse_visits = k * int((active & ~refined).sum())
    statistics = dict(
        threshold=threshold,
        gain=gain,
        source_rows=active.size,
        active_rows=int(active.sum()),
        gain_eligible_rows=int(gate.sum()),
        refined_rows=int(refined.sum()),
        rejected_after_fine_rows=int((gate & ~refined).sum()),
        sparse_high_entries=entries,
        reference_encoding_values=2 * values.size,
        range_observation_values=values.size,
        proposed_lazy_fine_encoding_values=fine_visits,
        proposed_lazy_coarse_encoding_values=coarse_visits,
        proposed_lazy_total_encoding_values=fine_visits + coarse_visits,
        proposed_lazy_extra_encoding_values=k * int((gate & ~refined).sum()),
        proposed_trial_code_write_bytes=256 * int(gate.sum()),
        proposed_accepted_trial_code_read_bytes=256 * int(refined.sum()),
        logical_header_and_sparse_bytes=6 * active.size + 2 * entries,
        proposed_single_row_source_trial_and_packet_bytes=1024
        + 256
        + 2
        + 2 * threshold,
    )
    return Selection(
        codes, steps, centers, refined, gate, degree.astype(np.uint16), statistics
    )


def multiply(selection, weights, *, threshold):
    # The returned FP32 integer from the old reference is exact in this narrow
    # format. A proposed integrated output unit can merge as I32 before the
    # existing FP32 boundary; these casts are numerical reference operations.
    values, work = corrected_dot(selection.codes, weights, threshold=threshold)
    assert work["matrix_high_vectors"] == 0
    integer = values.astype(np.int32)
    np.testing.assert_array_equal(values, integer.astype(np.float32))
    sums = weight_sums(weights)
    corrected = integer.astype(np.int64) + selection.centers[..., None].astype(
        np.int64
    ) * sums[:, None].astype(np.int64)
    assert np.abs(corrected).max(initial=0) < 2**24
    corrected = corrected.astype(np.int32)
    full_codes = selection.codes.astype(np.int32) + selection.centers[..., None].astype(
        np.int32
    )
    oracle = (full_codes.astype(np.float64) @ weights.astype(np.float64)).astype(
        np.int32
    )
    np.testing.assert_array_equal(corrected, oracle)
    work.update(
        offset_correction_vectors=0,
        offset_padded_components=0,
        offset_uncached_sum_read_bytes=0,
        offset_once_per_context_sum_read_bytes=0,
        prepared_weight_sum_padded_bytes=0,
    )
    for plane in range(weights.shape[0]):
        rows = int(np.count_nonzero(selection.centers[plane]))
        for first in range(0, weights.shape[-1], 128):
            assert np.any(weights[plane, :, first : first + 128])
            work["prepared_weight_sum_padded_bytes"] += 256
            if np.any(sums[plane, first : first + 128]):
                work["offset_correction_vectors"] += rows
                work["offset_padded_components"] += 128 * rows
                work["offset_uncached_sum_read_bytes"] += 256 * rows
                work["offset_once_per_context_sum_read_bytes"] += 256 * bool(rows)
    return corrected.astype(np.float32) * selection.steps[..., None], corrected, work
