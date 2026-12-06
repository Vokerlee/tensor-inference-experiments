"""Known D_n/coset decoding applied to compatible F2 weight preparation.

Integer spatial Q maps to integer G Q G^T exactly when all row/column sums
are even and the total is divisible by four. The sixteen parity patterns give
scaled D9 cosets. Conway--Sloane (1982), Algorithms2--3, supply the decoding
principle. A transformed INT8 box is an additional constraint, not covered by
their unbounded optimum. This is offline preparation, not a live controller.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from constrained_winograd_weights import (
    CompatibleWeights,
    recover_spatial,
    round_filters,
)


G2 = np.array([[2, 0, 0], [1, 1, 1], [1, -1, 1], [0, 0, 2]], np.int64)


@dataclass(frozen=True)
class Decoded:
    spatial: np.ndarray
    valid: np.ndarray
    squared_errors: np.ndarray


@lru_cache(maxsize=1)
def parity_patterns():
    masks = ((np.arange(512)[:, None] >> np.arange(9)) & 1).reshape(-1, 3, 3)
    result = masks[
        np.all(masks.sum(1) % 2 == 0, axis=1) & np.all(masks.sum(2) % 2 == 0, axis=1)
    ]
    assert len(result) == 16
    return result


def decode(values, *, limit=None):
    """Decode the unbounded lattice, or select a bounded finite candidate.

    For each parity, nearest coordinate rounding plus a single +/-2 correction
    gives an unbounded coset optimum. With a transformed box, try all18 such
    corrections and reject invalid points. This finite bounded family is NOT
    guaranteed to contain a globally optimal bounded point or any valid point.
    RNE and stable pattern/candidate order define ties in FP64 squared error.
    """
    if (
        not isinstance(values, np.ndarray)
        or values.dtype != np.float64
        or values.ndim != 3
        or values.shape[1:] != (3, 3)
        or not len(values)
        or not np.isfinite(values).all()
        or np.abs(values).max() > 1024
        or (limit is not None and (type(limit) is not int or not 1 <= limit <= 127))
    ):
        raise ValueError(
            "finite bounded FP64 N,3,3 targets and optional box1..127 required"
        )
    output = np.zeros(values.shape, np.int16)
    scores = np.full(len(values), np.inf)
    adjustments = np.zeros((19, 9), np.int64)
    for i in range(9):
        adjustments[1 + 2 * i, i] = -2
        adjustments[2 + 2 * i, i] = 2
    for start in range(0, len(values), 128):
        target = values[start : start + 128]
        best = scores[start : start + 128]
        chosen = output[start : start + 128]
        for pattern in parity_patterns():
            nearest = 2 * np.rint((target - pattern) / 2).astype(np.int64) + pattern
            candidates = nearest[:, None] + adjustments.reshape(1, 19, 3, 3)
            valid = candidates.sum((2, 3)) % 4 == 0
            if limit is not None:
                transformed = G2 @ candidates @ G2.T
                assert np.all(transformed[valid] % 4 == 0)
                valid &= np.all(np.abs(transformed) <= 4 * limit, axis=(2, 3))
            costs = np.sum((candidates - target[:, None]) ** 2, axis=(2, 3))
            costs[~valid] = np.inf
            index = np.argmin(costs, axis=1)
            selected = costs[np.arange(len(target)), index]
            improve = selected < best
            chosen[improve] = candidates[np.arange(len(target)), index][improve]
            best[improve] = selected[improve]
    return Decoded(output, np.isfinite(scores), scores)


def improve_filters(weights, steps, *, fallback=None):
    """Use a valid coset candidate only when it improves the known fallback.

    The validated controlled-rounding preparation supplies a valid U8 fallback.
    Supplied fallbacks must correspond to this same input/step contract; quality
    is always measured against the actual supplied weights. No activation data.
    """
    if (
        weights.dtype != np.float32
        or weights.ndim != 3
        or weights.shape[1:] != (3, 3)
        or steps.dtype != np.float32
        or steps.shape != (len(weights),)
        or not np.isfinite(weights).all()
        or not np.isfinite(steps).all()
        or np.any(steps < np.finfo(np.float32).tiny)
    ):
        raise ValueError(
            "finite FP32 filters and normal positive per-filter steps required"
        )
    original = round_filters(weights, steps) if fallback is None else fallback
    q0 = recover_spatial(original.transformed)
    if q0.shape != weights.shape:
        raise ValueError("fallback shape must match filters")
    np.testing.assert_array_equal(q0, original.spatial)
    normalized = weights.astype(np.float64) / steps[:, None, None]
    old_error = np.sum((normalized - q0) ** 2, axis=(1, 2))
    nearest = decode(normalized)
    bounded = decode(normalized, limit=127)
    take = bounded.valid & (bounded.squared_errors < old_error)
    q = np.where(take[:, None, None], bounded.spatial, q0).astype(np.int64)
    numerator = G2 @ q @ G2.T
    assert np.all(numerator % 4 == 0)
    u = numerator // 4
    assert np.abs(u).max() <= 127
    np.testing.assert_array_equal(recover_spatial(u), q)
    final = np.sum((normalized - q) ** 2, axis=(1, 2))
    assert np.all(final <= old_error)
    unbounded_u4 = G2 @ nearest.spatial.astype(np.int64) @ G2.T
    return CompatibleWeights(
        u.astype(np.int8),
        q.astype(np.int16),
        dict(
            filters=len(weights),
            strictly_improved_filters=int(take.sum()),
            kept_fallback_filters=int((~take).sum()),
            no_valid_bounded_family=int((~bounded.valid).sum()),
            unbounded_selected_outside_box=int(
                np.any(np.abs(unbounded_u4) > 508, axis=(1, 2)).sum()
            ),
            matches_unbounded_sse=int((final == nearest.squared_errors).sum()),
            original_normalized_sse=float(np.sum(old_error)),
            final_normalized_sse=float(np.sum(final)),
            maximum_transformed_code=int(np.abs(u).max()),
            maximum_spatial_code=int(np.abs(q).max()),
        ),
    )
