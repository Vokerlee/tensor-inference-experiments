"""Common-scale real/imaginary INT8 codes with a bounded signed combination.

Fixed-half is a stronger simple control. Sum-aware observes an additional
current sum and reserves one rounding LSB. Neither algorithm is claimed novel.
The FP32 code-sum admission check is explicit; invalid ranges are rejected.
"""

from dataclasses import dataclass

import numpy as np

GUARDS = ("fixed-half", "sum-aware")


@dataclass(frozen=True)
class PairEncoding:
    codes: tuple
    steps: np.ndarray
    work: dict


def encode(values, guard, *, sign=1):
    if (
        guard not in GUARDS
        or type(sign) is not int
        or sign not in (-1, 1)
        or not isinstance(values, np.ndarray)
        or values.dtype != np.complex64
        or values.ndim < 2
        or min(values.shape) < 1
        or not np.isfinite(values).all()
    ):
        raise ValueError("finite complex64 rows and a declared range guard required")
    real, imag = values.real.copy(), values.imag.copy()
    component = np.maximum(np.abs(real), np.abs(imag))
    with np.errstate(over="ignore"):
        current_sum = (
            (real + imag if sign == 1 else real - imag)
            if guard == "sum-aware"
            else None
        )
    if current_sum is not None and not np.isfinite(current_sum).all():
        raise ValueError("current signed component range exceeded finite FP32")
    observed = (
        component if current_sum is None else np.maximum(component, np.abs(current_sum))
    )
    maximum = observed.max(axis=-1)
    limit = 126 if guard == "sum-aware" else 63
    ideal = np.where(maximum > 0, maximum.astype(np.float64) / limit, 1)
    steps = ideal.astype(np.float32)
    steps = np.where(
        steps.astype(np.float64) < ideal, np.nextafter(steps, np.float32(np.inf)), steps
    )
    if not np.isfinite(steps).all() or np.any(steps < np.finfo(np.float32).tiny):
        raise ValueError("a finite normal containing FP32 step is required")
    qr = np.rint(real / steps[..., None]).astype(np.int32)
    qi = np.rint(imag / steps[..., None]).astype(np.int32)
    qs = qr + qi if sign == 1 else qr - qi
    if any(np.abs(code).max(initial=0) > 127 for code in (qr, qi, qs)):
        raise ValueError(
            "rounded component codes and combination must fit symmetric INT8"
        )
    size, rows = values.size, maximum.size
    extra = int(guard == "sum-aware")
    return PairEncoding(
        tuple(code.astype(np.int8) for code in (qr, qi, qs)),
        steps,
        dict(
            observer_scalar_additions=extra * size,
            observer_scalar_absolute_values=(2 + extra) * size,
            observer_scalar_maximum_comparisons=(1 + extra) * size
            + rows * (values.shape[-1] - 1),
            integer_code_sum_additions=size,
            source_code_values=3 * size,
            source_scale_values=rows,
            scalar_divisions=2 * size,
            scalar_roundings=2 * size,
        ),
    )
