"""Bounded linear observations of joint input and coefficient error.

For Y=A W and Yq=Aq Wq, E R=(Aq-A)(Wq R)+A((Wq-W)R).
Prepare the two right-hand coefficient arrays offline. Runtime evaluates a
small declared number of linear reductions; no full receiving product is
needed. This standard identity is not a new theorem or a quality certificate.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Prepared:
    receiving: torch.Tensor
    coefficient_error: torch.Tensor

    @property
    def rank(self):
        return self.receiving.shape[1]

    @property
    def metadata_bytes(self):
        return sum(
            value.numel() * value.element_size()
            for value in (self.receiving, self.coefficient_error)
        )


def prepare(receiving, coefficient_error, *, dtype=torch.float32):
    """Store precomputed operator projections; feature dimensions may differ.

    Transform-domain input residuals and original spatial inputs need not have
    the same dimension. The two projections must share their observation rank.
    Dtype conversion occurs after computing the coefficient difference, so a
    small difference is not lost by subtracting rounded large projections.
    """
    if (
        receiving.ndim != 2
        or coefficient_error.ndim != 2
        or min(receiving.shape) < 1
        or min(coefficient_error.shape) < 1
        or receiving.shape[1] != coefficient_error.shape[1]
        or receiving.device != coefficient_error.device
        or not torch.isfinite(receiving).all()
        or not torch.isfinite(coefficient_error).all()
        or dtype not in (torch.float64, torch.float32, torch.bfloat16)
    ):
        raise ValueError("finite compatible nonempty linear projections required")
    left, right = receiving.to(dtype), coefficient_error.to(dtype)
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise ValueError("stored observer coefficients overflow")
    return Prepared(left, right)


def prepare_matmul(original, quantized, projection, *, dtype=torch.float32):
    """Convenience preparation for a fixed original/quantized matrix pair."""
    if (
        original.ndim != 2
        or quantized.shape != original.shape
        or projection.ndim != 2
        or projection.shape[0] != original.shape[1]
        or min(original.shape) < 1
        or min(projection.shape) < 1
        or original.device != quantized.device
        or original.device != projection.device
    ):
        raise ValueError("matching matrices and output projection required")
    original, quantized, projection = (
        original.double(),
        quantized.double(),
        projection.double(),
    )
    return prepare(
        quantized @ projection, (quantized - original) @ projection, dtype=dtype
    )


def observe(input_residual, original_input, prepared):
    """Accumulate using FP32 (or FP64 diagnostic) arithmetic.

    BF16 metadata is reconstructed numerically before reduction. This is a
    reference arithmetic choice, not a native BF16 observer timing claim.
    """
    if (
        input_residual.ndim != 2
        or original_input.ndim != 2
        or input_residual.shape[0] != original_input.shape[0]
        or input_residual.shape[1] != prepared.receiving.shape[0]
        or original_input.shape[1] != prepared.coefficient_error.shape[0]
        or input_residual.device != original_input.device
        or input_residual.device != prepared.receiving.device
        or not torch.isfinite(input_residual).all()
        or not torch.isfinite(original_input).all()
    ):
        raise ValueError("finite compatible residual and original-input rows required")
    dtype = (
        torch.float64 if prepared.receiving.dtype == torch.float64 else torch.float32
    )
    error = input_residual.to(dtype) @ prepared.receiving.to(dtype) + original_input.to(
        dtype
    ) @ prepared.coefficient_error.to(dtype)
    rows = len(input_residual)
    features = input_residual.shape[1] + original_input.shape[1]
    return error, {
        "rank": prepared.rank,
        "coefficient_bytes": prepared.metadata_bytes,
        "runtime_scalar_multiplications": rows * features * prepared.rank,
        "runtime_scalar_additions": rows * (features - 1) * prepared.rank,
        "residual_input_values": input_residual.numel(),
        "original_input_values": original_input.numel(),
        "observation_values": error.numel(),
        "scope": "two linear reductions only; excludes residual formation, norm, transforms and controller costs",
    }
