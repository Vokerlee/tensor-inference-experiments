"""Fold current-source mean repair into a floating-offset affine epilogue.

This adapts established affine/mean-bypass algebra; it is not a new quantizer
claim. Existing source codes/scales remain fixed. A current FP32 offset replaces
an integer center, requiring explicit side metadata and different rounding.
No original-weight bypass or additional matrix product is used.
"""

from dataclasses import dataclass

import numpy as np
import torch

from cuda_affine_group import DeviceSource, prepare


@dataclass(frozen=True)
class FloatingSource:
    device: DeviceSource
    offset: np.ndarray


def encode(values, source, *, device):
    if values.dtype != np.float32 or values.shape != source.codes.shape:
        raise ValueError("FP32 values and matching affine source required")
    prepared = prepare(source, device=device)
    code_mean = source.codes.sum(-1, dtype=np.int32).astype(np.float32) * np.float32(
        1 / 256
    )
    if source.mode == "zero-point9-unsigned":
        # The signed LOW representation already subtracts128 from each code.
        code_mean -= np.float32(128)
    offset = values.mean(-1, dtype=np.float32) - code_mean * source.steps
    return FloatingSource(prepared, offset)


@torch.inference_mode()
def product(source, weights, weight_steps):
    if (
        weights.dtype != np.int8
        or weights.shape != (256, 128)
        or weight_steps.dtype != np.float32
        or weight_steps.shape != (128,)
    ):
        raise ValueError("signed W8 K256/N128 bank with FP32 scales required")
    prepared = source.device
    device = prepared.low.device
    bank = torch.from_numpy(np.ascontiguousarray(weights.T)).to(device).T
    merged = torch._int_mm(prepared.low, bank).float()
    if prepared.high is not None:
        merged.add_(torch._int_mm(prepared.high, bank).float() * 256)
    scaled = merged * prepared.steps[:, None]
    scales = torch.from_numpy(np.ascontiguousarray(weight_steps)).to(device)
    scaled.mul_(scales[None])
    weight_sum = weights.sum(0, dtype=np.int32).astype(np.float32) * weight_steps
    sums = torch.from_numpy(weight_sum).to(device)
    offset = torch.from_numpy(source.offset.reshape(-1, 1).copy()).to(device)
    return merged, scaled + offset * sums[None]
