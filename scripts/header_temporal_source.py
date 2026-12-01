"""Choose a certified temporal source grid using only compact range headers.

This conservative BFP policy chooses a common seven-bit source grid or the
original per-frame eight-bit grid. It needs no candidate transform scan or
receiving matrix product. The common-grid bound certifies INT8 F(2,3) input
transforms. It does not certify neural-network quality or causal decisions
outside the four source frames already supplied by the caller.
"""

from dataclasses import dataclass

import torch

from continuation_codec import recode
from zero_aware_temporal import evaluate as evaluate_selected


@dataclass(frozen=True)
class HeaderPlan:
    original_exponents: torch.Tensor
    common_exponents: torch.Tensor
    eligible: torch.Tensor
    spread: torch.Tensor
    direct_vectors: torch.Tensor
    block: int


def plan(headers, *, group, block=256, maximum_spread=1):
    if block not in (128, 256) or group < 1 or block % group or maximum_spread not in (0, 1, 2):
        raise ValueError("aligned physical K and maximum exponent spread0..2 required")
    grouping = block // group
    original = headers.exponents(8, grouping=grouping)
    needed = headers.exponents(7, grouping=grouping)
    active = headers.active
    if original.ndim != 3 or original.shape[0] != 4:
        raise ValueError("four source frames with row/K range headers required")
    active = active.reshape(*active.shape[:-1], -1, grouping).any(-1)
    maximum = torch.where(active, needed, -1000).amax(0)
    minimum = torch.where(active, needed, 1000).amin(0)
    common = torch.where(active.any(0), maximum, 0)
    spread = torch.where(active.any(0), maximum - minimum, 0)
    # Within spread0..2, an active cell's maximum remains far above half a
    # shared step. Recoding therefore preserves this whole-K zero identity.
    a, b, c, d = active.int().unbind(0)
    direct = a + 2 * b + 2 * c + d
    eligible = (spread <= maximum_spread) & (direct > 4)
    return HeaderPlan(original, common, eligible, spread, direct, block)


def materialize(cells, source_plan, weights):
    if (weights.block != source_plan.block
            or cells.codes.shape != (*source_plan.original_exponents.shape[:2],
                                     source_plan.original_exponents.shape[-1] * weights.block)
            or weights.eligible.shape != source_plan.eligible.shape[-1:]):
        raise ValueError("matching encoded source, header plan and prepared K/N window required")
    selected = source_plan.eligible & weights.eligible[None]
    exponent = torch.where(selected[None], source_plan.common_exponents[None],
                           source_plan.original_exponents)
    codes = recode(cells, exponent, block=weights.block)
    return codes, exponent, selected


def evaluate(cells, source_plan, weights, *, force_direct=False):
    codes, exponent, selected = materialize(cells, source_plan, weights)
    output, stats = evaluate_selected(codes, exponent, weights, force_direct=force_direct,
                                      fast_allowed=selected)
    # The numerical oracle still checks actual transformed integers. Those
    # checks must agree with the header certificate; they are not the selector.
    if not force_direct and sum(stats["fast_rows_per_group"]) != int(selected.sum()):
        raise ValueError("header certificate and numerical fast-path oracle disagree")
    stats["selected_precision_row_k_groups"] = {
        "8-direct": int((~selected).sum()), "header7-fast": int(selected.sum()),
    }
    return output, stats
