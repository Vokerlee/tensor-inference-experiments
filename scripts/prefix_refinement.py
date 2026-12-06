"""Causal chunked A9 trial with early rejection to an exact source A8 grid.

The current row's range and both steps are already known. No matrix product or
future row selects a mode. A failed trial stops at a lane boundary and re-encodes
the retained FP32 row as A8. One LOW trial and a bounded bitmask are retained.
NumPy/Python objects are numerical reference storage, not synthesized hardware.
"""

from dataclasses import dataclass

import numpy as np


RATIOS = (8, 16, 32, 64, 128, 256)
LANES = (1, 8, 16, 32, 64, 128, 256)


@dataclass(frozen=True)
class Encoding:
    codes: np.ndarray
    steps: np.ndarray
    refined: np.ndarray
    fine_visits: np.ndarray
    degree_seen: np.ndarray
    statistics: dict


def degree_budget(k, outputs, ratio):
    """Pessimistic full-trial cost surrogate, not an optimal energy decision.

    ratio is one global extra-encoding/repair cost ratio. Full consumer width,
    rather than the N128 panel width, prices reuse. Early rejection and other
    datapath/traffic obligations must be compared separately.
    """
    if (
        type(k) is not int
        or not 1 <= k <= 256
        or type(outputs) is not int
        or outputs < 1
        or type(ratio) is not int
        or ratio not in RATIOS
    ):
        raise ValueError("K256, full positive output width and a global ratio required")
    return min(k, ratio * k // outputs)


def encode(values, coarse_steps, fine_steps, *, threshold, lanes):
    if (
        values.dtype != np.float32
        or values.ndim != 3
        or min(values.shape) < 1
        or not 1 <= values.shape[-1] <= 256
        or not np.isfinite(values).all()
        or type(threshold) is not int
        or not 0 <= threshold <= values.shape[-1]
        or type(lanes) is not int
        or lanes not in LANES
    ):
        raise ValueError(
            "finite FP32 source groups, bounded threshold and lane count required"
        )
    for steps in (coarse_steps, fine_steps):
        if (
            steps.dtype != np.float32
            or steps.shape != values.shape[:-1]
            or not np.isfinite(steps).all()
            or np.any(steps < np.finfo(np.float32).tiny)
        ):
            raise ValueError("positive containing normal FP32 steps required")
    k = values.shape[-1]
    codes = np.zeros(values.shape, np.int32)
    chosen_steps = coarse_steps.copy()
    refined = np.zeros(values.shape[:-1], np.bool_)
    visits = np.zeros(values.shape[:-1], np.uint16)
    seen = np.zeros(values.shape[:-1], np.uint16)
    active = np.any(values != 0, axis=-1)
    coarse_visits = coarse_chunks = fine_chunks = rejected_early = 0
    for index in np.ndindex(values.shape[:-1]):
        if not active[index]:
            continue
        row = values[index]
        trial = np.empty(k, np.int8)
        flags = count = consumed = 0
        if threshold:
            for first in range(0, k, lanes):
                stop = min(first + lanes, k)
                q = np.rint(row[first:stop] / fine_steps[index]).astype(np.int32)
                if np.any(np.abs(q.astype(np.int64)) > 255):
                    raise ValueError("fine step does not contain its row")
                high = (q + 128) // 256
                trial[first:stop] = (q - 256 * high).astype(np.int8)
                mask = high != 0
                packed = np.packbits(mask, bitorder="little").tobytes()
                flags |= int.from_bytes(packed, "little") << first
                count += int(np.count_nonzero(mask))
                consumed = stop
                fine_chunks += 1
                if count > threshold:
                    break
        visits[index], seen[index] = consumed, count
        if 0 < count <= threshold and consumed == k:
            full_mask = np.unpackbits(
                np.frombuffer(flags.to_bytes((k + 7) // 8, "little"), np.uint8),
                bitorder="little",
            )[:k].astype(bool)
            high = np.where(full_mask, np.where(trial < 0, 1, -1), 0)
            codes[index] = trial.astype(np.int32) + 256 * high
            chosen_steps[index] = fine_steps[index]
            refined[index] = True
        else:
            for first in range(0, k, lanes):
                stop = min(first + lanes, k)
                q = np.rint(row[first:stop] / coarse_steps[index]).astype(np.int32)
                if np.any(np.abs(q.astype(np.int64)) > 127):
                    raise ValueError("coarse step does not contain its row")
                codes[index][first:stop] = q
                coarse_chunks += 1
            coarse_visits += k
            rejected_early += int(consumed < k)
    fine_values = int(visits.sum(dtype=np.uint64))
    rejected = active & ~refined
    return Encoding(
        codes,
        chosen_steps,
        refined,
        visits,
        seen,
        dict(
            threshold=threshold,
            lanes=lanes,
            source_rows=active.size,
            active_rows=int(active.sum()),
            refined_rows=int(refined.sum()),
            coarse_rows=int(rejected.sum()),
            fine_encoder_values=fine_values,
            coarse_encoder_values=coarse_visits,
            total_encoder_values=fine_values + coarse_visits,
            full_trial_lazy_encoder_values=int(active.sum()) * k + coarse_visits,
            avoided_fine_encoder_values=int(active.sum()) * k - fine_values,
            fine_chunks=fine_chunks,
            coarse_chunks=coarse_chunks,
            rejected_before_full_trial_rows=rejected_early,
            range_observation_values=values.size,
            retained_fp32_row_bytes=4 * k,
            retained_trial_low_bytes=k,
            retained_trial_mask_bytes=(k + 7) // 8,
            limitations="Range observation precedes encoding; row is retained until mode resolves. Buffers, metadata/counters, ports and queue schedule are not a complete hardware implementation.",
        ),
    )
