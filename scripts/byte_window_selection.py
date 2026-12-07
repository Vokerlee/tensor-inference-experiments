"""Pure source-only exact byte-window selection, without Torch or model I/O.

Shared by functional receiving and physical packet experiments. The selection
uses current headers and bounded degree comparisons, not histogram searches.
"""

import numpy as np

LIMITS = (0, 1, 2, 4, 8, 16, 32, 64)
FAMILIES = ("binary", "middle", "header")


def anchors(codes, zero_point, *, limit, family, floating=False):
    if family not in FAMILIES or type(limit) is not int or limit not in LIMITS:
        raise ValueError("known current-window family/limit required")
    if (
        codes.dtype != np.int32
        or codes.ndim != 2
        or not len(codes)
        or not 1 <= codes.shape[1] <= 256
        or np.any((codes < 0) | (codes > 511))
    ):
        raise ValueError("current unsigned9 source required")
    m, k = codes.shape
    zero_point = np.asarray(zero_point)
    if (
        zero_point.shape != (m,)
        or not np.issubdtype(zero_point.dtype, np.integer)
        or np.any((zero_point < 0) | (zero_point > 511))
        or type(floating) is not bool
    ):
        raise ValueError(
            "integer zero points0..511 and explicit floating mode required"
        )
    lower = np.count_nonzero(codes >= 256, axis=1)
    upper = (lower > limit) & (k - lower <= limit)
    anchor = np.where(upper, 384, 128).astype(np.int16)
    degree = np.where(upper, k - lower, lower)
    modes = upper.astype(np.uint8)

    def center(a):
        return a - 128 if floating else a - zero_point

    candidates = []
    if family in ("middle", "header"):
        candidates.append(np.full(m, 256, np.int16))
    if family == "header":
        candidates.append(np.clip(zero_point, 128, 384).astype(np.int16))
    for mode, candidate in enumerate(candidates, 2):
        d = np.count_nonzero(
            (codes < candidate[:, None] - 128) | (codes > candidate[:, None] + 127),
            axis=1,
        )
        better = (d <= limit) & (
            (degree > limit)
            | (d < degree)
            | ((d == degree) & (center(candidate) == 0) & (center(anchor) != 0))
        )
        anchor = np.where(better, candidate, anchor).astype(np.int16)
        degree = np.where(better, d, degree)
        modes[better] = mode
    return anchor, modes, degree
