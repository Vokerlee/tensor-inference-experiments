"""Local spatial basis and constant-vector transport through affine normalization.

Orthogonal normalization invariance is established linear algebra. The affine
channel gains must depend only on statistics invariant to this spatial basis;
pointwise nonlinearities and token/channel-wise normalizers do not generally
satisfy that condition. Floating-point rounding/quantization are extra errors.
"""

import numpy as np

from spatial_precision import haar, join_tiles, split_tiles


def basis(values, *, inverse=False, size=4):
    """Block-diagonal orthogonal map on H/W; actual incomplete edges are identity."""
    value = np.asarray(values)
    if (
        value.ndim != 4
        or min(value.shape) < 1
        or value.dtype not in (np.float32, np.float64)
        or not np.isfinite(value).all()
    ):
        raise ValueError("finite floating NHWC values required")
    if size not in (2, 4, 8):
        raise ValueError("supported power-of-two spatial extent required")
    out = value.copy()
    for batch in range(len(value)):
        blocks, hh, ww = split_tiles(value[batch], size)
        if len(blocks):
            out[batch, :hh, :ww] = join_tiles(haar(blocks, inverse=inverse), hh, ww)
    return out


def constant(shape, *, size=4, dtype=np.float32):
    """U times the all-one spatial vector: size at each LL, zero details, one edges."""
    if len(shape) != 4 or min(shape) < 1:
        raise ValueError("positive NHWC shape required")
    n, h, w, _ = shape
    return basis(np.ones((n, h, w, 1), dtype=dtype), size=size)


def affine(values, gain, bias, *, size=4):
    """Apply right channel gain and transformed spatial constant bias.

    This is the real-arithmetic affine form. Matching a framework's multiply,
    addcmul and residual ordering is a separate numerical experiment.
    """
    value = np.asarray(values)
    gain, bias = np.asarray(gain), np.asarray(bias)
    if gain.shape != (value.shape[-1],) or bias.shape != gain.shape:
        raise ValueError("one gain and bias for each channel required")
    return value * gain + constant(value.shape, size=size, dtype=value.dtype) * bias
