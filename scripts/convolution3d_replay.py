"""Independent common-region inverse/reference math for encoded3D evidence.

Uses NumPy and exact descriptor verification; imports no Torch/runtime producer.
FP32 inverse results are checked against FP64 real-linear maps with an explicit
absolute rounding envelope, not reproduced as vendor-specific reduction trees.
"""

from functools import lru_cache

import numpy as np

from symbolic_fourier_46 import sfc4_46
from tensor_filter_forms import axis_f2, lift_spatial, tensor_product


SCHEMES = (
    "direct-im2col",
    "spatial-f2",
    "spatial-sfc46",
    "full-3d-f2",
    "temporal-f2-spatial-sfc46",
)


@lru_cache(maxsize=4)
def coefficients(kind):
    if kind == "spatial-f2":
        axis = np.array([[1, 1, 1, 0], [0, 1, -1, -1]], np.float64)
        return np.kron(axis, axis).T
    if kind == "spatial-sfc46":
        form = sfc4_46()
        form.verify()
    elif kind == "full-3d-f2":
        axis = axis_f2()
        form = tensor_product(axis, tensor_product(axis, axis))
        form.verify()
    elif kind == "temporal-f2-spatial-sfc46":
        form = tensor_product(axis_f2(), lift_spatial(sfc4_46()))
        form.verify()
    else:
        raise ValueError("a transformed convolution scheme is required")
    return form.output.astype(np.float64) / form.denominator


def assemble(values, kind, regions, outputs):
    """Independent explicit output-coordinate mapping, instead of producer views."""
    result = np.empty((regions, outputs, 2, 4, 4), values.dtype)
    for r in range(regions):
        for t, y, x in np.ndindex(2, 4, 4):
            if kind == "direct-im2col":
                coordinate = 0
                row = r * 32 + t * 16 + y * 4 + x
            elif kind == "spatial-f2":
                coordinate = 2 * (y % 2) + x % 2
                row = (2 * (y // 2) + x // 2) * 2 * regions + t * regions + r
            elif kind == "spatial-sfc46":
                coordinate = 4 * y + x
                row = t * regions + r
            elif kind == "full-3d-f2":
                coordinate = 4 * t + 2 * (y % 2) + x % 2
                row = (2 * (y // 2) + x // 2) * regions + r
            elif kind == "temporal-f2-spatial-sfc46":
                coordinate = t * 16 + y * 4 + x
                row = r
            else:
                raise ValueError("known common-region convolution scheme required")
            result[r, :, t, y, x] = values[coordinate, row]
    return result


def inverse(products, kind, regions):
    rows = {
        "direct-im2col": 32,
        "spatial-f2": 8,
        "spatial-sfc46": 2,
        "full-3d-f2": 4,
        "temporal-f2-spatial-sfc46": 1,
    }
    planes = {
        "direct-im2col": 1,
        "spatial-f2": 16,
        "spatial-sfc46": 46,
        "full-3d-f2": 64,
        "temporal-f2-spatial-sfc46": 184,
    }
    if (
        kind not in SCHEMES
        or type(regions) is not int
        or regions < 1
        or products.ndim != 3
        or products.shape[:2] != (planes[kind], rows[kind] * regions)
        or products.shape[-1] < 1
        or products.dtype != np.float32
        or not np.isfinite(products).all()
    ):
        raise ValueError(
            "matching finite FP32 plane products and positive region count required"
        )
    if kind == "direct-im2col":
        value = products.astype(np.float64)
        absolute = np.abs(value)
    else:
        a = coefficients(kind)
        value = np.einsum("pmn,po->omn", products.astype(np.float64), a)
        absolute = np.einsum(
            "pmn,po->omn", np.abs(products.astype(np.float64)), np.abs(a)
        )
    return (
        assemble(value, kind, regions, products.shape[-1]),
        assemble(absolute, kind, regions, products.shape[-1]),
    )


def check_inverse(products, kind, regions, bias, actual):
    if (
        not isinstance(bias, np.ndarray)
        or bias.shape != (products.shape[-1],)
        or bias.dtype != np.float32
        or not np.isfinite(bias).all()
    ):
        raise ValueError("matching finite FP32 bias required")
    exact, absolute = inverse(products, kind, regions)
    expected_bias = bias[None, :, None, None, None].astype(np.float64)
    exact += expected_bias
    absolute += np.abs(expected_bias)
    if (
        actual.shape != exact.shape
        or actual.dtype != np.float32
        or not np.isfinite(actual).all()
    ):
        raise ValueError("matching finite FP32 inverse output required")
    eps = np.finfo(np.float32).eps
    gamma = 4096 * eps / (1 - 4096 * eps)
    bound = gamma * absolute + np.finfo(np.float32).tiny
    error = np.abs(actual.astype(np.float64) - exact)
    if not (error <= bound).all():
        raise ValueError("FP32 inverse exceeds the absolute rounding envelope")
    return dict(
        inverse_values=actual.size,
        maximum_inverse_envelope_fraction=float(np.max(error / bound)),
    )


def reference(patches, weight, bias, actual):
    """FP64 C-major valid convolution, independent of the Torch reference path."""
    regions, channels = patches.shape[:2]
    outputs = weight.shape[0]
    rows = np.stack(
        [
            patches[:, :, t : t + 3, y : y + 3, x : x + 3]
            for t, y, x in np.ndindex(2, 4, 4)
        ],
        axis=1,
    )
    rows = rows.reshape(regions * 32, -1).astype(np.float64)
    if weight.shape != (outputs, channels, 3, 3, 3) or bias.shape != (outputs,):
        raise ValueError("matching dense3x3x3 weights and bias required")
    expected = np.empty((regions * 32, outputs), np.float64)
    bound = np.empty_like(expected)
    count = rows.shape[-1]
    eps = np.finfo(np.float64).eps
    gamma = (4 * count + 8) * eps / (1 - (4 * count + 8) * eps)
    for first in range(0, outputs, 128):
        w = weight[first : first + 128].reshape(-1, count).T.astype(np.float64)
        expected[:, first : first + 128] = rows @ w + bias[None, first : first + 128]
        bound[:, first : first + 128] = (
            gamma * (np.abs(rows) @ np.abs(w) + np.abs(bias[None, first : first + 128]))
            + np.finfo(np.float64).tiny
        )
    expected = expected.reshape(regions, 2, 4, 4, outputs).transpose(0, 4, 1, 2, 3)
    bound = bound.reshape(regions, 2, 4, 4, outputs).transpose(0, 4, 1, 2, 3)
    if (
        actual.shape != expected.shape
        or actual.dtype != np.float64
        or not np.isfinite(actual).all()
        or not (np.abs(actual - expected) <= bound).all()
    ):
        raise ValueError(
            "stored FP64 reference differs from independent valid convolution"
        )
    return actual.size
