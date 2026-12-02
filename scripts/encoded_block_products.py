"""Reuse actual encoded K-partial operands without repeating quantization.

Integer-valued BF16 products use the selected generic product backend. This
is a numerical executor, not a native INT8 packed reader or a hardware timer.
"""

from math import ceil

import torch

from block_scale_formats import Weights
from winograd_streaming import product


def multiply(codes: torch.Tensor, scales: torch.Tensor, weights: Weights):
    if (
        codes.ndim != 4
        or min(codes.shape) < 1
        or codes.dtype != torch.int8
        or scales.dtype != torch.float32
        or scales.shape != codes.shape[:-1]
        or weights.codes.dtype != torch.int8
        or weights.scales.dtype != torch.float32
        or weights.block != codes.shape[-1]
        or weights.codes.shape[:2] != (codes.shape[0], codes.shape[2] * codes.shape[3])
        or weights.scales.shape
        != (codes.shape[0], codes.shape[2], weights.codes.shape[-1])
        or any(
            value.device != codes.device
            for value in (scales, weights.codes, weights.scales)
        )
    ):
        raise ValueError(
            "matching encoded[planes,rows,partials,K] and prepared weights required"
        )
    result = None
    for group in range(codes.shape[2]):
        start = group * weights.block
        left = codes[:, :, group].to(torch.bfloat16).contiguous()
        right = (
            weights.codes[:, start : start + weights.block]
            .to(torch.bfloat16)
            .contiguous()
        )
        partial = product(left, right)
        partial = partial * scales[:, :, group, None] * weights.scales[:, group, None]
        result = partial if result is None else result + partial
    groups = scales.numel()
    return result, {
        "activation_groups": groups,
        "activation_scale_logical_bits": 32 * groups,
        "integer_partial_vectors": groups * ceil(weights.codes.shape[-1] / 128),
        "output_dequant_scalar_multiplications": 2 * groups * weights.codes.shape[-1],
    }
