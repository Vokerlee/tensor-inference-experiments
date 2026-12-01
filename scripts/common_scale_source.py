"""Certify temporal INT8 headroom using headers of already encoded sources.

Each frame/row/K header contains its symmetric INT8 magnitude and binary
exponent. A shared exponent bounds every recoded source by63, hence each
two-term temporal transform by126. This is a conservative BFP control, not
a new Winograd identity. It intentionally rounds existing INT8 codes rather
than observing the original floating-point source again.
"""

from dataclasses import dataclass

import torch

from producer_grid_winograd import shift_round
from zero_aware_temporal import evaluate as evaluate_selected


@dataclass(frozen=True)
class CommonSource:
    codes: torch.Tensor
    exponents: torch.Tensor
    recoded: torch.Tensor
    common_exponents: torch.Tensor
    eligible: torch.Tensor
    spread: torch.Tensor
    magnitude: torch.Tensor
    boundary_policy: str


def prepare(codes, exponents, *, block=256, maximum_spread=1, magnitude=None,
            boundary_policy="containing"):
    if (codes.dtype != torch.int8 or codes.ndim != 3 or codes.shape[0] != 4
            or min(codes.shape) < 1 or block not in (128, 256) or codes.shape[-1] % block
            or (codes == -128).any() or exponents.dtype != torch.int32
            or exponents.shape != (*codes.shape[:2], codes.shape[-1] // block)
            or exponents.device != codes.device or (exponents.abs() > 50).any()
            or maximum_spread not in (0, 1, 2)
            or boundary_policy not in ("containing", "nearest")):
        raise ValueError("four symmetric INT8 sources, bounded exponents and spread0..2 required")
    grouped = codes.reshape(*codes.shape[:2], -1, block).to(torch.int32)
    actual = grouped.abs().amax(-1)
    if magnitude is None:
        magnitude = actual
    elif (magnitude.shape != exponents.shape or magnitude.dtype != torch.int32
          or magnitude.device != codes.device or not torch.equal(magnitude, actual)):
        raise ValueError("exact magnitude headers required; reference rechecks their integrity")
    # A128-entry integer LUT in hardware; no floating-point logarithm.
    magnitudes = torch.arange(128, device=codes.device, dtype=torch.int32)
    offset = torch.zeros_like(magnitudes, dtype=torch.int32)
    threshold = 126 if boundary_policy == "containing" else 127
    for candidate in range(-5, 3):
        # Containment requires m<=63*2**candidate. Nearest permits the
        # endpoint63.5 and resolves its tie to the largest legal code63.
        fits = (2 * magnitudes * (1 << max(-candidate, 0))) <= (threshold << max(candidate, 0))
        offset = torch.where(fits, torch.minimum(offset, torch.full_like(offset, candidate)), offset)
    offset = torch.where(magnitudes > 63,
                         torch.where(magnitudes <= threshold, torch.ones_like(offset),
                                     torch.full_like(offset, 2)), offset)
    needed = exponents + offset[magnitude.long()]
    active = magnitude > 0
    maximum = torch.where(active, needed, -1000).amax(0)
    minimum = torch.where(active, needed, 1000).amin(0)
    any_active = active.any(0)
    common = torch.where(any_active, maximum, 0)
    if (common.abs() > 50).any():
        raise ValueError("common exponent outside the temporal product contract")
    spread = torch.where(any_active, maximum - minimum, 0)
    shifts = torch.where(active, common[None] - exponents, 0)
    recoded = shift_round(grouped, shifts[..., None].clamp(-30, 30))
    if boundary_policy == "nearest":
        recoded = recoded.clamp(-63, 63)
    # Oracle assertions, not a deployed per-element range selector.
    if (recoded.abs() > 63).any():
        raise ValueError("header certificate failed")
    recoded_magnitude = shift_round(magnitude, shifts.clamp(-30, 30))
    if boundary_policy == "nearest":
        recoded_magnitude = recoded_magnitude.clamp_max(63)
    coarse_active = (recoded_magnitude > 0).int()
    direct = coarse_active[0] + 2 * coarse_active[1] + 2 * coarse_active[2] + coarse_active[3]
    eligible = (spread <= maximum_spread) & (direct > 4)
    return CommonSource(codes, exponents, recoded.reshape(codes.shape).to(torch.int8),
                        common[None].expand_as(exponents), eligible, spread, magnitude, boundary_policy)


def evaluate(source, weights, *, force_direct=False):
    selected = source.eligible & weights.eligible[None]
    grouped_shape = (*source.codes.shape[:2], -1, weights.block)
    mixed = torch.where(selected[None, :, :, None], source.recoded.reshape(grouped_shape),
                        source.codes.reshape(grouped_shape)).reshape(source.codes.shape)
    exponents = torch.where(selected[None], source.common_exponents, source.exponents)
    output, stats = evaluate_selected(mixed, exponents, weights, force_direct=force_direct,
                                      fast_allowed=selected)
    stats["selected_precision_row_k_groups"] = {
        "8-direct": int((~selected).sum()), "common7-fast": int(selected.sum()),
    }
    return output, stats
