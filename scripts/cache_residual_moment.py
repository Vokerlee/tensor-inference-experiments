"""Weight-only shared directions and bounded residual-moment research oracle.

Low-rank residual correction is established prior art. This reference reuses
existing receiving geometry and tests moments shared across convolution taps.
Neither the moment payload nor its output epilogue is a native cache format.
Runtime projection is expressed as scalar/vector reductions, not a dense GEMM;
all coefficient loads, reductions and vector correction work still need pricing.
"""

from dataclasses import dataclass

import torch

from activation_rounding import prepare_geometry


def principal_basis(weight, group=128, rank=4):
    geometry = prepare_geometry(weight, rank, group)
    # Reverse so every prefix spans the largest receiving directions.
    directions = geometry.factor.double().flip(-1)
    basis, _ = torch.linalg.qr(directions, mode='reduced')
    return basis, geometry.eigenvalues


@dataclass(frozen=True)
class ResidualMoments:
    reconstructed: torch.Tensor
    codes: torch.Tensor
    exponents: torch.Tensor


def encode(values, base, source_exponents, basis, *, bits=8):
    """Store normalized residual projections with weight-derived static scales.

    Inputs are [pixels,channel_groups,G], basis [channel_groups,G,rank]. The
    input base must be an unclipped nearest-rounded integer/POT grid. Moment
    exponents depend only on the prepared basis and moment width, not samples.
    Reconstructed values are an offline evaluation oracle, not recovered BF16.
    """
    if (values.dtype != torch.bfloat16 or values.ndim != 3 or min(values.shape) < 1
            or base.shape != values.shape or source_exponents.shape != values.shape[:2]
            or source_exponents.dtype != torch.int32 or (source_exponents < -150).any() or (source_exponents > 128).any()
            or basis.ndim != 3
            or tuple(basis.shape[:2]) != tuple(values.shape[1:]) or basis.shape[-1] not in (1, 2, 4)
            or not isinstance(bits, int) or isinstance(bits, bool) or bits not in range(2, 9)
            or any(tensor.device != values.device for tensor in (base, source_exponents, basis))
            or not all(torch.isfinite(tensor).all() for tensor in (values, base, basis))):
        raise ValueError('matching finite source/base cells, prepared rank1/2/4 basis and moment width2..8 required')
    normalized = torch.ldexp(values.double() - base.double(), -source_exponents[..., None])
    if (normalized.abs() > .5 + 1e-12).any():
        raise ValueError('source residual exceeds a half-step; unclipped nearest rounding required')
    directions = basis.double()
    bound = directions.abs().sum(1) * .5
    limit = (1 << (bits - 1)) - 1
    exponent = torch.where(bound > 0, (bound / limit).log2().ceil(), 0).int()
    step = torch.ldexp(torch.ones_like(bound), exponent)
    moments = (normalized[..., None] * directions[None]).sum(2)
    codes = (moments / step[None]).round().to(torch.int32)
    if (codes.abs() > limit).any():
        raise ValueError('containing moment scale failed')
    restored = codes.double() * step[None]
    correction = (restored[:, :, None] * directions[None]).sum(-1)
    correction = torch.ldexp(correction, source_exponents[..., None])
    reconstructed = base.double() + correction
    if not torch.isfinite(reconstructed).all():
        raise ValueError('moment reconstruction outside finite range')
    return ResidualMoments(reconstructed, codes.to(torch.int8), exponent)
