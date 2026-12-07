"""Current-row symmetric INT8 scales for matched regional convolution controls.

No calibration data or persistent activation state is used. POT preserves the
existing containing-scale reference; linear uses explicitly rounded binary32
division and nearest-even codes. Gradual underflow is part of this CPU contract.
"""

from dataclasses import dataclass

import numpy as np

from probe_spatial_affine_winograd import quantize


ENCODINGS = ("pot", "linear")


@dataclass(frozen=True)
class EncodedRows:
    codes: np.ndarray
    steps: np.ndarray
    exponents: np.ndarray | None
    minimum_step_clamped_groups: int


def encode_rows(values, encoding):
    """Quantize each first-axis row over all its remaining coordinates."""
    values = np.asarray(values)
    if (
        values.dtype != np.float32
        or values.ndim < 2
        or min(values.shape) < 1
        or not np.isfinite(values).all()
        or encoding not in ENCODINGS
    ):
        raise ValueError("finite nonempty FP32 rows and pot/linear encoding required")
    axes = tuple(range(1, values.ndim))
    if encoding == "pot":
        codes, exponent = quantize(values, axes, 8)
        with np.errstate(under="ignore"):
            steps = np.ldexp(np.ones(len(values), np.float32), exponent)
        if not np.isfinite(steps).all() or np.any(steps <= 0):
            raise ValueError("POT step lies outside the positive finite FP32 domain")
        return EncodedRows(codes, steps, exponent, 0)
    maximum = np.max(np.abs(values), axis=axes)
    with np.errstate(under="ignore"):
        step = maximum / np.float32(127)
        minimum = np.nextafter(np.float32(0), np.float32(1))
    clamped = (maximum > 0) & (step == 0)
    step = np.where(maximum == 0, np.float32(1), np.maximum(step, minimum))
    expanded = step.reshape((len(values),) + (1,) * (values.ndim - 1))
    with np.errstate(under="ignore"):
        rounded = np.rint(values / expanded)
    if not np.isfinite(rounded).all() or np.abs(rounded).max() > 127:
        raise ValueError("linear normalization exceeded the symmetric INT8 domain")
    return EncodedRows(rounded.astype(np.int8), step, None, int(clamped.sum()))
