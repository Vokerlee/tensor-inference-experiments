"""Known weight-L1 dot bounds for every source-presence pattern, without GEMM.

Weights and source codes are symmetric INT8. The table uses no activation
calibration or current magnitude reduction. It is a stronger prepared control,
not a new range theorem. Source-presence bits select already prepared entries.
"""

import numpy as np


def prepared_table(weights):
    """Return [16 presence patterns, 2 retained roles] universal bounds.

    weights is one oriented inverse column: [4, N<=128, K<=256]. A retains
    coordinates0/1/2, B1/2. Max is over actual output lanes; every source scalar
    is bounded by127. Coordinate3 is immediately retired, not stored in B.
    """
    if (
        weights.dtype.kind not in "iu"
        or weights.ndim != 3
        or weights.shape[0] != 4
        or not 1 <= weights.shape[1] <= 128
        or not 1 <= weights.shape[2] <= 256
        or np.any(weights < -127)
        or np.any(weights > 127)
    ):
        raise ValueError("four symmetric INT8 weight coordinates required")
    norms = np.abs(weights.astype(np.int32)).sum(-1, dtype=np.int64)
    result = np.zeros((16, 2), np.int64)
    for pattern in range(16):
        for role, coordinates in enumerate(((0, 1, 2), (1, 2))):
            keep = [i for i in coordinates if pattern & (1 << i)]
            result[pattern, role] = 127 * norms[keep].sum(0).max() if keep else 0
    return result


def byte_width(bound):
    if type(bound) is not int or bound < 0:
        raise ValueError("nonnegative Python integer bound required")
    return 0 if bound == 0 else 2 if bound <= 32767 else 3 if bound <= 8388607 else 4
