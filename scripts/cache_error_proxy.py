"""Bounded-cell precision proxies from source9 codes and rounding information.

These are input reconstruction bounds, not downstream/task certificates. The
reference materializes candidates; a hardware controller must pay reductions,
rounding and metadata costs. A source9 fallback preserves the original late-RNE
contract rather than reconstructing arbitrary BF16 values from its payload.
"""

from dataclasses import dataclass
import math

import torch

from continuation_codec import encode, quantize


@dataclass(frozen=True)
class CellCandidate:
    bits: int
    values: torch.Tensor
    relative_bound: torch.Tensor


def candidates(values, *, widths=(3, 4, 6, 8), norm='l2'):
    if (values.dtype != torch.bfloat16 or values.ndim != 2 or values.shape[0] < 1
            or values.shape[1] not in (16, 32, 64, 128, 256) or not torch.isfinite(values).all()
            or norm not in ('l2', 'linf')):
        raise ValueError('finite complete BF16 source cells and l2/linf proxy required')
    widths = tuple(dict.fromkeys(widths))
    if not widths or any(not isinstance(bits, int) or isinstance(bits, bool) or bits not in range(2, 9) for bits in widths):
        raise ValueError('nonempty integer candidate widths2..8 required')
    group = values.shape[1]
    source = encode(values, group=group, header_format='class12')
    original = source.codes.double()
    active = source.headers.active.flatten()
    exponent8 = source.headers.exponents(8)
    if norm == 'l2':
        measure = lambda tensor: torch.linalg.vector_norm(tensor, dim=-1)
        radius = math.sqrt(group) / 2
    else:
        measure = lambda tensor: tensor.abs().amax(-1)
        radius = .5
    lower = (measure(original) - radius).clamp_min(0)
    result = []
    for bits in sorted(widths):
        codes, exponents = quantize(source, bits, block=group)
        # Compare on the source8 grid so the source scale cancels in the ratio.
        residual = original - torch.ldexp(codes.double(), exponents - exponent8)
        upper = measure(residual) + radius
        ratio = torch.where(lower > 0, upper / lower, torch.inf)
        ratio = torch.where(active, ratio, 0)
        approximation = torch.ldexp(codes.double(), exponents)
        # Retained integer/class12 format cannot represent an endpoint whose
        # approximate maximum has an exponent outside the BF16 header domain.
        legal = ((exponents.flatten() + bits - 2 <= 127)
                 & (exponents.flatten() + bits - 2 >= -133)) | ~active
        ratio = torch.where(legal, ratio, torch.inf)
        result.append(CellCandidate(bits, approximation, ratio))
    return result


def select(values, choices, tolerance):
    """Choose the smallest certified input-relative width, else original source.

    Returned original values for mode9 are an offline evaluation oracle. An
    actual mixed reader must retain source9, never pretend it can decode BF16.
    """
    if not isinstance(tolerance, (int, float)) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('finite nonnegative input-relative tolerance required')
    if (values.dtype != torch.bfloat16 or values.ndim != 2 or not choices
            or len({choice.bits for choice in choices}) != len(choices)
            or any(choice.values.shape != values.shape or choice.relative_bound.shape != values.shape[:1]
                   or choice.values.device != values.device or choice.relative_bound.device != values.device
                   or (choice.relative_bound < 0).any() or choice.relative_bound.isnan().any() for choice in choices)):
        raise ValueError('matching complete source-cell candidates required')
    selected = torch.full(values.shape[:1], 9, device=values.device, dtype=torch.int32)
    approximation = values.double().clone()
    bound = torch.zeros(values.shape[:1], device=values.device, dtype=torch.float64)
    for candidate in sorted(choices, key=lambda item: item.bits):
        take = (selected == 9) & (candidate.relative_bound <= tolerance)
        selected = torch.where(take, candidate.bits, selected)
        approximation = torch.where(take[:, None], candidate.values, approximation)
        bound = torch.where(take, candidate.relative_bound, bound)
    return selected, approximation, bound
