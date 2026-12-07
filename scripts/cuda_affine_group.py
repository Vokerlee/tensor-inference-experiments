"""Functional CUDA/CPU INT8 group products for established affine8/affine9.

This is experiment-side execution, not a target-chip timing model. Affine9
uses signed LOW plus required binary HIGH, with the128 offset compensated.
Products are converted to FP32 before exact integer merging, retaining the
proposed128-FP32 return contract. No policy/comparator GEMM is executed.
"""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class DeviceSource:
    low: torch.Tensor
    high: torch.Tensor | None
    centers: torch.Tensor
    steps: torch.Tensor
    rows_shape: tuple


def prepare(source, *, device):
    codes = source.codes
    if (
        codes.ndim != 3
        or not 1 <= codes.shape[0] <= 2
        or not 1 <= codes.shape[1] <= 128
        or codes.shape[2] != 256
        or source.steps.dtype != np.float32
        or source.steps.shape != codes.shape[:2]
        or not np.isfinite(source.steps).all()
        or np.any(source.steps <= 0)
        or source.centers is None
        or source.centers.dtype != np.int16
        or source.centers.shape != codes.shape[:2]
    ):
        raise ValueError("affine source with two or fewer M128/K256 planes required")
    centers = source.centers.astype(np.int32)
    high = None
    if source.mode == "zero-point9-unsigned":
        if (
            codes.dtype != np.int32
            or np.any((codes < 0) | (codes > 511))
            or np.any((centers < -511) | (centers > 0))
        ):
            raise ValueError("unsigned9 source codes required")
        low = ((codes & 255) - 128).astype(np.int8)
        high = (codes >> 8).astype(np.int8)
        centers += 128
    elif source.mode == "zero-point8":
        if codes.dtype != np.int8 or np.any((centers < -127) | (centers > 128)):
            raise ValueError("signed8 source codes required")
        low = codes
    else:
        raise ValueError("established zero-point8 or zero-point9 source required")

    def tensor(value, dtype):
        return torch.from_numpy(np.ascontiguousarray(value)).to(device, dtype=dtype)

    return DeviceSource(
        tensor(low.reshape(-1, 256), torch.int8),
        tensor(high.reshape(-1, 256), torch.int8) if high is not None else None,
        tensor(centers.reshape(-1), torch.float32),
        tensor(source.steps.reshape(-1), torch.float32),
        codes.shape[:2],
    )


@torch.inference_mode()
def product(source, weights, weight_steps):
    if (
        weights.dtype != np.int8
        or weights.ndim != 2
        or weights.shape[0] != 256
        or not 8 <= weights.shape[1] <= 128
        or weights.shape[1] % 8
        or weight_steps.dtype != np.float32
        or weight_steps.shape != (weights.shape[1],)
        or not np.isfinite(weight_steps).all()
        or np.any(weight_steps <= 0)
    ):
        raise ValueError("signed W8/K256/N8..128 bank and FP32 column scales required")
    device = source.low.device
    # Column-major RHS is explicit; no dependence on incidental NumPy strides.
    bank = torch.from_numpy(np.ascontiguousarray(weights.T)).to(device).T
    merged = torch._int_mm(source.low, bank).float()
    if source.high is not None:
        high = torch._int_mm(source.high, bank).float()
        high.mul_(256)
        merged.add_(high)
    sums = torch.from_numpy(weights.sum(0, dtype=np.int32)).to(device).float()
    merged.add_(source.centers[:, None] * sums[None])
    # Separate eager operations preserve the previously verified rounding order.
    scaled = merged * source.steps[:, None]
    scales = torch.from_numpy(np.ascontiguousarray(weight_steps)).to(device)
    scaled.mul_(scales[None])
    return merged, scaled
