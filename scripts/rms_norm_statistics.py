"""Conservative whole-row budgets from an existing BF16 RMS reduction.

The producer must supply its FP32 squared mean and a valid normal-arithmetic
flag. This module never reconstructs a norm by inverting a rounded reciprocal.
It is an FP32 research contract, not certification of an unspecified device.
"""

from dataclasses import dataclass
import math
import struct

import torch


UNIT_DENOMINATOR = 1 << 24


def require_width(width):
    if (
        not isinstance(width, int)
        or isinstance(width, bool)
        or width < 1
        or width & (width - 1)
        or width + 2 >= UNIT_DENOMINATOR
    ):
        raise ValueError("power-of-two row width with (N+2)*2^-24 < 1 required")


def lower_coefficient(width):
    """FP32 value below N/(1+gamma_(N+2)), computed from an exact dyadic."""
    require_width(width)
    numerator = width * (UNIT_DENOMINATOR - width - 2)
    exact = math.ldexp(float(numerator), -24)
    bits = struct.unpack("<I", struct.pack("<f", exact))[0]
    return struct.unpack("<f", struct.pack("<I", bits - 1))[0]


def normal_square_domain(source_float32, squared):
    """Check flags on the producer's existing cast/square intermediates.

    Call only for the exact cast of BF16 inputs and its FP32 square. BF16
    significands make normal squares exact. Reject nonzero terms whose square
    or division by N may underflow. These are additional tensor operations in
    this prototype; a future fused producer must price their flags and export.
    """
    if (
        source_float32.shape != squared.shape
        or source_float32.ndim < 2
        or source_float32.dtype != torch.float32
        or squared.dtype != torch.float32
        or source_float32.device != squared.device
        or min(source_float32.shape) < 1
    ):
        raise ValueError("matching nonempty producer FP32 cast/square required")
    width = source_float32.shape[-1]
    require_width(width)
    threshold = width * torch.finfo(torch.float32).tiny
    return (
        torch.isfinite(squared) & ((source_float32 == 0) | (squared >= threshold))
    ).all(dim=-1)


@dataclass(frozen=True)
class RowSquaredNormLower:
    mean: torch.Tensor
    lower: torch.Tensor
    valid: torch.Tensor
    width: int

    @classmethod
    def from_mean(cls, mean, domain_valid, width):
        """Convert a supplied ordinary FP32 reduction under its stated domain.

        Assumes at most N+2 rounded positive-sum/mean operations, exact normal
        BF16 squares and no unreported intermediate overflow. With
        gamma_t=t*u/(1-t*u), mean/(1+gamma_t) is a lower estimate of the exact
        squared mean. A downward coefficient and one downward product step
        retain this relation. Invalid rows have lower=0 and valid=False.
        """
        require_width(width)
        if (
            mean.ndim < 1
            or min(mean.shape) < 1
            or mean.dtype != torch.float32
            or domain_valid.shape != mean.shape
            or domain_valid.dtype != torch.bool
            or domain_valid.device != mean.device
        ):
            raise ValueError(
                "matching FP32 means and boolean row-domain flags required"
            )
        scaled = mean * lower_coefficient(width)
        valid = (
            domain_valid & torch.isfinite(mean) & (mean >= 0) & torch.isfinite(scaled)
        )
        downward = torch.nextafter(scaled, torch.zeros_like(scaled))
        return cls(
            mean.detach(),
            torch.where(valid, downward, torch.zeros_like(downward)),
            valid,
            width,
        )

    def flatten(self):
        return RowSquaredNormLower(
            self.mean.reshape(-1),
            self.lower.reshape(-1),
            self.valid.reshape(-1),
            self.width,
        )

    def rows(self, start, stop):
        if self.mean.ndim != 1:
            raise ValueError("flatten producer rows before slicing a row batch")
        return RowSquaredNormLower(
            self.mean[start:stop],
            self.lower[start:stop],
            self.valid[start:stop],
            self.width,
        )
