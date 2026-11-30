"""Guard temporal F(2,3) against a direct path using identical encoded tensors.

Known Winograd algebra; this tests integer representability and path contracts,
not a new filtering identity. Source scales are per frame; weight scales are
shared across the three temporal taps. One physical N window is handled here.
"""

from dataclasses import dataclass

import torch

from winograd_streaming import product


@dataclass(frozen=True)
class TemporalWeights:
    codes: torch.Tensor  # [3, padded C, O<=128], symmetric INT8
    exponents: torch.Tensor  # [C/K, O], shared by temporal taps
    transformed: torch.Tensor  # [4, padded C, O], INT32 before guard
    eligible: torch.Tensor  # [C/K], one output window
    block: int


def prepare(codes: torch.Tensor, exponents: torch.Tensor, block: int = 256) -> TemporalWeights:
    if (codes.dtype != torch.int8 or codes.ndim != 3 or codes.shape[0] != 3
            or min(codes.shape) < 1 or codes.shape[-1] > 128 or block not in (128, 256)
            or codes.shape[1] % block or (codes == -128).any()
            or exponents.dtype != torch.int32 or exponents.device != codes.device
            or exponents.shape != (codes.shape[1] // block, codes.shape[-1])
            or (exponents.abs() > 50).any()):
        raise ValueError("symmetric INT8 temporal weights, finite exponent domain and physical K/N required")
    a, b, c = codes.to(torch.int32).unbind(0)
    transformed = torch.stack((a, a + b + c, a - b + c, c))
    grouped = transformed.reshape(4, -1, block, codes.shape[-1])
    eligible = grouped.abs().amax((0, 2, 3)) <= 127
    return TemporalWeights(codes, exponents, transformed, eligible, block)


def _dot(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    return product(lhs.to(torch.bfloat16), rhs.to(torch.bfloat16))


def evaluate(codes: torch.Tensor, exponents: torch.Tensor, weights: TemporalWeights,
             *, force_direct: bool = False) -> tuple[torch.Tensor, dict]:
    """Use four legal integer products, otherwise six direct products per row/K.

    The guard only aligns/transforms codes. It issues no matrix product to
    decide eligibility. FP32 exact-integer bounds apply per K; cross-K sums
    retain the same order in both paths. Hardware setup and traffic are unpriced.
    """
    if (codes.dtype != torch.int8 or codes.ndim != 3 or codes.shape[0] != 4
            or min(codes.shape) < 1 or codes.shape[-1] != weights.codes.shape[1]
            or codes.device != weights.codes.device or (codes == -128).any()
            or exponents.dtype != torch.int32 or exponents.device != codes.device
            or exponents.shape != (4, codes.shape[1], codes.shape[2] // weights.block)
            or (exponents.abs() > 50).any()):
        raise ValueError("compatible frame-local INT8 codes/scales in the bounded exponent domain required")
    accumulated = None
    statistics = {"K": weights.block, "N": 128, "force_direct": force_direct,
                  "fast_rows_per_group": [], "direct_rows_per_group": [],
                  "issued_partial_vectors": 0}
    for group in range(codes.shape[-1] // weights.block):
        start, end = group * weights.block, (group + 1) * weights.block
        current = codes[..., start:end]
        current_exponents = exponents[..., group]
        active = current.ne(0).any(-1)
        anchor = torch.where(active, current_exponents, 1000).amin(0)
        anchor = torch.where(active.any(0), anchor, 0)
        shifts = torch.where(active, current_exponents - anchor[None], 0)
        aligned = current.to(torch.int64) << shifts[..., None].clamp(0, 31)
        a, b, c, d = aligned.unbind(0)
        transformed = torch.stack((a - c, b + c, c - b, b - d))
        eligible = ((aligned.abs().amax((0, 2)) <= 127)
                    & (transformed.abs().amax((0, 2)) <= 127)
                    & weights.eligible[group])
        if force_direct:
            eligible = torch.zeros_like(eligible)
        fast = eligible.nonzero().flatten()
        direct = (~eligible).nonzero().flatten()
        scale = weights.exponents[group]
        partial = torch.empty(codes.shape[1], 2, weights.codes.shape[-1],
                              dtype=torch.float32, device=codes.device)
        if fast.numel():
            lhs = transformed[:, fast].to(torch.int8)
            rhs = weights.transformed[:, start:end].to(torch.int8)
            products = _dot(lhs, rhs)
            p0, p1, p2, p3 = products.unbind(0)
            numerator = torch.stack((2 * p0 + p1 + p2, p1 - p2 - 2 * p3), dim=1)
            partial[fast] = torch.ldexp(numerator, anchor[fast, None, None] + scale[None, None] - 1)
        if direct.numel():
            result = []
            for output in range(2):
                total = None
                for tap in range(3):
                    lhs = current[output + tap, direct][None]
                    rhs = weights.codes[tap, start:end][None]
                    values = _dot(lhs, rhs)[0]
                    values = torch.ldexp(values, current_exponents[output + tap, direct, None]
                                          + scale[None])
                    total = values if total is None else total + values
                result.append(total)
            partial[direct] = torch.stack(result, dim=1)
        accumulated = partial if accumulated is None else accumulated + partial
        statistics["fast_rows_per_group"].append(fast.numel())
        statistics["direct_rows_per_group"].append(direct.numel())
        statistics["issued_partial_vectors"] += 4 * fast.numel() + 6 * direct.numel()
    if not torch.isfinite(accumulated).all():
        raise ValueError("nonfinite temporal result")
    return accumulated, statistics
