"""Offline degree-four headroom bound for arbitrary integer recentering.

A feasible signed-byte window omits at most four sorted queries, so its retained
extremes lie among the five smallest/largest values. Enumerating their fifteen
possible omissions is complete for this bounded rule. Sorting is OFFLINE; this
is not an implementable free source observer or a claim of new interval algebra.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Oracle:
    centers: np.ndarray
    degrees: np.ndarray
    admissible: np.ndarray


def admit(fine):
    """Find every degree<=4 recoding with HIGH in {-1,0,1}, |center|<=383.

    Rejected rows have a saturated degree5 sentinel and unspecified center0.
    Integer bounds additionally ensure every query has a representable HIGH.
    Results need not be the cheapest hardware representation for admitted rows.
    """
    if (
        fine.dtype != np.int32
        or fine.ndim != 3
        or min(fine.shape) < 1
        or not 8 <= fine.shape[-1] <= 256
        or np.any(np.abs(fine.astype(np.int64)) > 510)
    ):
        raise ValueError(
            "bounded INT32 plane/row/query vectors of width8..256 required"
        )
    ordered = np.sort(fine, axis=-1)
    domain_lower = np.maximum(ordered[..., -1] - 383, -383)
    domain_upper = np.minimum(ordered[..., 0] + 384, 383)
    centers = np.zeros(fine.shape[:-1], np.int16)
    degrees = np.full(fine.shape[:-1], 5, np.uint8)
    for omitted_low in range(5):
        for omitted_high in range(5 - omitted_low):
            lower = np.maximum(domain_lower, ordered[..., -1 - omitted_high] - 127)
            upper = np.minimum(domain_upper, ordered[..., omitted_low] + 128)
            valid = lower <= upper
            outside = (fine < lower[..., None] - 128) | (fine > lower[..., None] + 127)
            count = outside.sum(axis=-1)
            better = valid & (count < degrees)
            centers[better] = lower[better]
            degrees[better] = count[better]
    return Oracle(centers, degrees, degrees <= 4)
