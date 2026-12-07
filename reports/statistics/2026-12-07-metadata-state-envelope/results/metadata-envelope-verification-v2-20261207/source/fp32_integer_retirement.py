"""Exact bounded integer correction through an FP32 result port.

Assumes correctly rounded binary32 arithmetic and a correct I8 LOW dot encoded
as FP32 with canonical positive zero. No FP8 or analog-dot accuracy is assumed.
Validation scans below are offline reference guards, not runtime observers.
"""

import numpy as np


def merge(low_dot, high_dot, centers, weight_sums):
    """Return FP32 integer values before source/weight scaling, without I32.

    K<=256, degree(HIGH)<=4, |HIGH|<=2, |W|<=128 imply |LOWdot|<=2^22 and
    |HIGHdot|<=1024. The center and weight-sum limits make their product <2^24.
    A valid full query |q|<=510 additionally bounds the final sum by16711680.
    These conditions keep both additions and multiplication exactly integral.
    """
    if (
        low_dot.dtype != np.float32
        or low_dot.ndim != 2
        or not low_dot.size
        or high_dot.dtype != np.float32
        or high_dot.shape != low_dot.shape
        or centers.dtype != np.int16
        or centers.shape != (low_dot.shape[0],)
        or weight_sums.dtype != np.float32
        or weight_sums.shape != (low_dot.shape[1],)
        or min(low_dot.shape) < 1
        or max(low_dot.shape) > 128
    ):
        raise ValueError("FP32 LOW/HIGH dots, I16 centers and FP32 SUMW required")
    for a, bound in ((low_dot, 2**22), (high_dot, 1024), (weight_sums, 32768)):
        if (
            not np.isfinite(a).all()
            or np.any(a != np.rint(a))
            or np.abs(a).max(initial=0) > bound
        ):
            raise ValueError("integer-valued FP32 inputs exceed the K256 bounds")
    if np.any((low_dot == 0) & np.signbit(low_dot)):
        raise ValueError("LOW port must use canonical positive integer zero")
    if np.abs(centers.astype(np.int32)).max(initial=0) > 383:
        raise ValueError("center exceeds the shared-query bound")
    offset = np.multiply(
        centers.astype(np.float32)[:, None], weight_sums[None], dtype=np.float32
    )
    first = np.add(low_dot, np.ldexp(high_dot, 8), dtype=np.float32)
    result = np.add(first, offset, dtype=np.float32)
    if np.abs(result).max(initial=0) > 510 * 128 * 256:
        raise ValueError("final integer exceeds the full-query bound")
    return result
