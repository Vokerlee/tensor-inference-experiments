"""Offline F(2,3) filter rounding with exact spatial/Winograd compatibility.

Controlled matrix rounding is established mathematics (Knuth, 1995). This
bounded enumeration is a preparation control, not a live activation policy or
a claim of a new rounding theorem. One common weight step must be used by all
16 transformed coefficients of a filter. Hardware execution is separate.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import numpy as np


G = np.array([[1, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0, 0, 1]])
L = np.array([[1, 0, 0, 0], [0, 1, -1, 0], [0, 0, 0, 1]], dtype=np.int64)
Z = np.array([-1, 1, 1, -1], dtype=np.int64)
SIGNS = Z[:, None] * Z[None, :]


@dataclass(frozen=True)
class CompatibleWeights:
    transformed: np.ndarray
    spatial: np.ndarray
    statistics: dict


@lru_cache(maxsize=1)
def rounding_classes():
    """All 65536 binary matrices, grouped by their eight integer margins.

    Candidate order is increasing 16-bit mask number and defines tie breaking.
    The largest class contains 90 matrices; this is exhaustively checked.
    """
    numbers = np.arange(65536, dtype=np.uint32)
    masks = ((numbers[:, None] >> np.arange(16)) & 1).astype(np.int64)
    masks = masks.reshape(-1, 4, 4)
    margins = np.concatenate((masks.sum(2), masks.sum(1)), axis=1)
    keys, inverse = np.unique(margins, return_inverse=True, axis=0)
    order = np.argsort(inverse, kind="stable")
    boundaries = np.r_[0, np.cumsum(np.bincount(inverse))]
    classes = {}
    for index, key in enumerate(keys):
        candidates = masks[order[boundaries[index] : boundaries[index + 1]]]
        delta = L @ (candidates * SIGNS) @ L.T
        classes[tuple(key)] = (candidates.astype(np.int8), delta)
    assert len(classes) == 16145
    assert max(len(value[0]) for value in classes.values()) == 90
    return classes


def recover_spatial(transformed):
    """Left inverse L U L^T; exact for the validated integer input domain."""
    values = np.asarray(transformed)
    if values.shape[-2:] != (4, 4) or not np.issubdtype(values.dtype, np.integer):
        raise ValueError("integer transformed filters ending in 4,4 required")
    if np.any(values < -127) or np.any(values > 127):
        raise ValueError("symmetric INT8 transformed coefficients required")
    values = values.astype(np.int64)
    if np.any(values @ Z) or np.any(Z @ values):
        raise ValueError("both Winograd null constraints must hold")
    result = L @ values @ L.T
    assert np.array_equal(G @ result @ G.T, values)
    return result


def _exact_entry(weight, step, row, column):
    """Exact rational boundary fallback; input FP32 scalars are exact dyadics."""
    result = Fraction(0)
    for i in range(3):
        for j in range(3):
            result += (
                Fraction(float(G[row, i]))
                * Fraction(float(weight[i, j]))
                * Fraction(float(G[column, j]))
            )
    return result * int(SIGNS[row, column]) / Fraction(float(step))


def round_filters(weights, steps):
    """Choose minimum spatial SSE among margin-preserving floor/ceil choices.

    Inputs are N FP32 3x3 filters and N containing, normal FP32 steps. All
    operations here prepare weights offline. Ambiguous FP64 integer boundaries
    are resolved with exact rationals; integral entries cannot round upwards.
    No clipping, calibration samples, retraining or per-coordinate scales.
    """
    if (
        not isinstance(weights, np.ndarray)
        or weights.dtype != np.float32
        or weights.ndim != 3
        or weights.shape[1:] != (3, 3)
        or not len(weights)
        or not np.isfinite(weights).all()
        or not isinstance(steps, np.ndarray)
        or steps.dtype != np.float32
        or steps.shape != (len(weights),)
        or not np.isfinite(steps).all()
        or np.any(steps < np.finfo(np.float32).tiny)
    ):
        raise ValueError(
            "finite FP32 N,3,3 filters and normal positive N steps required"
        )
    normalized = weights.astype(np.float64) / steps[:, None, None]
    # L bounds each spatial coefficient by four transformed coefficients.
    # This guard also bounds FP64 arithmetic used to identify floor intervals.
    if np.max(np.abs(normalized)) > 508 + 1e-9:
        raise ValueError("steps do not contain the transformed filter")
    values = (G @ normalized @ G.T) * SIGNS
    if np.max(np.abs(values)) > 127 + 1e-9:
        raise ValueError("steps do not contain the transformed filter")
    floor = np.floor(values).astype(np.int64)
    integral = np.zeros(values.shape, dtype=bool)
    # A conservative guard for two length-3 products/division, with bounded
    # normalized entries. Exact fallback handles zeros, ties and endpoints.
    ambiguous = np.abs(values - np.rint(values)) <= 1e-9
    for n, row, column in np.argwhere(ambiguous):
        exact = _exact_entry(weights[n], steps[n], row, column)
        if abs(exact) > 127:
            raise ValueError("steps do not exactly contain the transformed filter")
        floor[n, row, column] = exact.numerator // exact.denominator
        integral[n, row, column] = exact.denominator == 1
    margins = -np.concatenate((floor.sum(2), floor.sum(1)), axis=1)
    keys, inverse = np.unique(margins, return_inverse=True, axis=0)
    order = np.argsort(inverse, kind="stable")
    boundaries = np.r_[0, np.cumsum(np.bincount(inverse))]
    result = np.empty(values.shape, dtype=np.int8)
    candidate_counts = np.zeros(91, dtype=np.int64)
    classes = rounding_classes()
    for group, key in enumerate(keys):
        if tuple(key) not in classes:
            raise ArithmeticError("exact zero-margin floor must have feasible margins")
        masks, delta = classes[tuple(key)]
        indices = order[boundaries[group] : boundaries[group + 1]]
        for first in range(0, len(indices), 128):
            batch = indices[first : first + 128]
            base = L @ (floor[batch] * SIGNS) @ L.T
            target = normalized[batch] - base
            errors = np.sum((target[:, None] - delta[None]) ** 2, axis=(-2, -1))
            forbidden = np.any(
                integral[batch, None] & masks[None].astype(bool), axis=(-2, -1)
            )
            errors[forbidden] = np.inf
            if not np.all(np.isfinite(errors).any(1)):
                raise ArithmeticError("no admissible controlled rounding")
            selected = np.argmin(errors, axis=1)
            rounded = (floor[batch] + masks[selected]) * SIGNS
            if np.any(np.abs(rounded) > 127):
                raise ArithmeticError("controlled rounding exceeded INT8")
            result[batch] = rounded
            candidate_counts += np.bincount((~forbidden).sum(1), minlength=91)
    spatial = recover_spatial(result).astype(np.int16)
    return CompatibleWeights(
        result,
        spatial,
        dict(
            filters=len(weights),
            exact_boundary_entries=int(ambiguous.sum()),
            admissible_candidates_histogram={
                str(n): int(count) for n, count in enumerate(candidate_counts) if count
            },
            maximum_transformed_code=int(np.max(np.abs(result.astype(np.int16)))),
            maximum_spatial_code=int(np.max(np.abs(spatial))),
        ),
    )


def containing_steps(maximum, limit=127):
    """Normal FP32 ceiling of a nonnegative FP64 maximum divided by limit."""
    values = np.asarray(maximum, dtype=np.float64)
    if (
        not np.isfinite(values).all()
        or np.any(values < 0)
        or type(limit) is not int
        or not 1 <= limit <= 32767
    ):
        raise ValueError("finite nonnegative maxima and a positive code limit required")
    ideal = np.where(values > 0, values / limit, 1)
    steps = ideal.astype(np.float32)
    steps = np.where(
        steps.astype(np.float64) < ideal,
        np.nextafter(steps, np.float32(np.inf)),
        steps,
    )
    if (
        not np.isfinite(steps).all()
        or np.any(steps < np.finfo(np.float32).tiny)
        or np.any(steps.astype(np.float64) * limit < values)
    ):
        raise ValueError("normal finite containing steps unavailable")
    return steps
