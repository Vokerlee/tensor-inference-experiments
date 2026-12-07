"""Current-row A8/A9 selection with one LOW array row and bounded refinement.

This reference materializes both encodings. A lazy hardware encoder retaining
the necessary FP32 row could compute A8 only on rejection; that optimization
is counted separately and is not implemented here.
"""

from dataclasses import dataclass

import numpy as np

from one_sided_post_precision import split256


@dataclass(frozen=True)
class Refinement:
    codes: np.ndarray
    steps: np.ndarray
    precision: np.ndarray
    statistics: dict


def select_refinement(coarse, fine, *, threshold):
    if type(threshold) is not int or threshold not in (0, 1, 2, 4, 8):
        raise ValueError("a declared global degree threshold is required")
    for encoding, limit in ((coarse, 127), (fine, 255)):
        if (
            encoding.codes.dtype != np.int32
            or encoding.steps.dtype != np.float32
            or encoding.codes.ndim != 3
            or not 1 <= encoding.codes.shape[-1] <= 256
            or min(encoding.codes.shape) < 1
            or encoding.steps.shape != encoding.codes.shape[:-1]
            or np.any(np.abs(encoding.codes.astype(np.int64)) > limit)
            or not np.isfinite(encoding.steps).all()
            or np.any(encoding.steps <= 0)
        ):
            raise ValueError("bounded post-transform A8/A9 encodings required")
    if coarse.codes.shape != fine.codes.shape or not np.array_equal(
        np.any(coarse.codes != 0, axis=-1), np.any(fine.codes != 0, axis=-1)
    ):
        raise ValueError("encodings must have identical source-row occupancy")
    _, high = split256(fine.codes)
    degree = np.count_nonzero(high, axis=-1)
    chosen = (degree > 0) & (degree <= threshold)
    codes = np.where(chosen[..., None], fine.codes, coarse.codes).astype(np.int32)
    steps = np.where(chosen, fine.steps, coarse.steps).astype(np.float32)
    low, remaining_high = split256(codes)
    assert np.all(np.count_nonzero(remaining_high, axis=-1) <= threshold)
    assert np.array_equal(np.any(low != 0, axis=-1), np.any(coarse.codes != 0, axis=-1))
    return Refinement(
        codes,
        steps,
        np.where(chosen, 9, 8).astype(np.uint8),
        dict(
            threshold=threshold,
            refined_rows=int(chosen.sum()),
            total_rows=chosen.size,
            sparse_high_entries=int(degree[chosen].sum()),
            offline_encoding_values=2 * codes.size,
            proposed_lazy_fallback_encoding_values=int((~chosen).sum())
            * codes.shape[-1],
            proposed_lazy_fine_encoding_values=codes.size,
        ),
    )
