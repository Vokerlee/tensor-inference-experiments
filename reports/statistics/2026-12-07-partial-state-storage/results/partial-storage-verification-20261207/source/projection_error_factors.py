"""Offline decomposition against native-weight and fixed-weight-grid references.

The remainder includes activation quantization AND the actual output's rounding.
It is not a pure activation-only error. No statistic here is a runtime selector.
"""

import math

import numpy as np


def components(remainder, weight):
    """Measure two same-shaped error arrays, including their cross term."""
    total = remainder + weight
    remainder_sse = float(np.square(remainder).sum(dtype=np.float64))
    weight_sse = float(np.square(weight).sum(dtype=np.float64))
    cross = float(2 * np.multiply(remainder, weight).sum(dtype=np.float64))
    total_sse = float(np.square(total).sum(dtype=np.float64))
    residual = total_sse - (remainder_sse + weight_sse + cross)
    tolerance = (
        64
        * np.finfo(np.float64).eps
        * max(total_sse, remainder_sse + weight_sse + abs(cross))
    )
    if not all(math.isfinite(v) for v in (total_sse, remainder_sse, weight_sse, cross)):
        raise ValueError("finite error-factor statistics required")
    if abs(residual) > tolerance:
        raise ArithmeticError("error-factor identity exceeds FP64 tolerance")
    norm_product = math.sqrt(remainder_sse) * math.sqrt(weight_sse)
    return dict(
        total_sse=total_sse,
        remainder_sse=remainder_sse,
        weight_sse=weight_sse,
        twice_inner_product=cross,
        cosine=cross / (2 * norm_product) if norm_product else None,
        identity_residual=residual,
        identity_tolerance=tolerance,
    )


def decompose(actual, weight_reference, native_reference, gate):
    """Return pooled/per-row factors and factors under a fixed receiving gate.

    All arguments have shape [sampled rows, output coordinates]. References are
    operational FP64 references, rather than exact real arithmetic. The gate is
    captured independently and is not recomputed under a changed activation.
    """
    arrays = [
        np.asarray(a, dtype=np.float64)
        for a in (actual, weight_reference, native_reference, gate)
    ]
    if arrays[0].ndim != 2 or not arrays[0].size:
        raise ValueError("nonempty rank-two output arrays required")
    if any(a.shape != arrays[0].shape or not np.isfinite(a).all() for a in arrays):
        raise ValueError("identically shaped finite arrays required")
    actual, weight_reference, native_reference, gate = arrays
    remainder = actual - weight_reference
    weight = weight_reference - native_reference
    return {
        name: dict(
            pooled=components(r, w),
            rows=[components(row_r, row_w) for row_r, row_w in zip(r, w, strict=True)],
        )
        for name, r, w in (
            ("unweighted", remainder, weight),
            ("fixed_gate", remainder * gate, weight * gate),
        )
    }
