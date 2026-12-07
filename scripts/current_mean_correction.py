"""Current-row mean corrections around an unchanged affine group product.

Static original/quantized weight sums are prepared without activation data.
Runtime corrections are scalar-vector operations, not extra matrix products.
The weight-mean bypass is related to CentriQ's original-weight mean term; these
unrotated K256 comparisons do not reproduce the complete method. Algebraic
mean matching does not imply bitwise finite-precision equivalence.
"""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class WeightMeans:
    original: np.ndarray
    quantized: np.ndarray
    difference: np.ndarray


@dataclass(frozen=True)
class SourceMeans:
    original: np.ndarray
    reconstructed: np.ndarray


def weight_means(weights, codes, scales):
    if (
        weights.dtype != np.float32
        or weights.shape != (128, 256)
        or codes.dtype != np.int8
        or codes.shape != (256, 128)
        or scales.dtype != np.float32
        or scales.shape != (128,)
    ):
        raise ValueError("native FP32 N128/K256 weights and matching W8 grid required")
    original = weights.astype(np.float64).sum(-1).astype(np.float32)
    quantized = np.multiply(
        codes.sum(0, dtype=np.int32).astype(np.float32), scales, dtype=np.float32
    )
    return WeightMeans(
        original, quantized, np.subtract(original, quantized, dtype=np.float32)
    )


def source_means(values, source):
    if (
        values.dtype != np.float32
        or values.shape != source.codes.shape
        or values.shape[-1] != 256
        or source.centers is None
    ):
        raise ValueError("native FP32 source and matching affine K256 grid required")
    original = values.mean(-1, dtype=np.float32)
    average_code = source.codes.sum(-1, dtype=np.int32).astype(np.float32) * np.float32(
        1 / 256
    )
    reconstructed = np.multiply(
        average_code + source.centers.astype(np.float32), source.steps, dtype=np.float32
    )
    return SourceMeans(original, reconstructed)


@torch.inference_mode()
def correct(base, moments, weights, *, mode):
    if (
        mode not in ("source", "weight", "joint")
        or base.dtype != torch.float32
        or base.ndim != 2
        or base.shape != (moments.original.size, 128)
    ):
        raise ValueError("declared correction and flat FP32 M/N128 product required")
    device = base.device

    def tensor(value):
        return torch.from_numpy(np.ascontiguousarray(value)).to(device)

    correction = None
    if mode in ("source", "joint"):
        residual = np.subtract(
            moments.original, moments.reconstructed, dtype=np.float32
        )
        correction = tensor(residual.reshape(-1, 1)) * tensor(weights.quantized[None])
    if mode in ("weight", "joint"):
        term = tensor(moments.original.reshape(-1, 1)) * tensor(
            weights.difference[None]
        )
        correction = term if correction is None else correction + term
    return base + correction
