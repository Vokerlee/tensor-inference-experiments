"""Exact affine recentering of F(2,3) inputs; established zero-point algebra.

A research plan and oracle, not a native format or target timing model.
No receiving GEMM determines the current-row legality guard. Scalar/vector
corrections and prepared weight-sum movement remain explicit runtime costs.
"""

from dataclasses import dataclass

import torch

from temporal_source_screen import aligned_source
from two_tap_temporal import pair_cost


@dataclass(frozen=True)
class AffinePlan:
    anchor: torch.Tensor
    transformed: torch.Tensor
    offsets: torch.Tensor
    eligible: torch.Tensor
    ordinary_eligible: torch.Tensor
    direct_vectors: torch.Tensor
    core_vectors: torch.Tensor
    correction_vectors: torch.Tensor


def plan(codes, exponents, block=256, *, mode='sum-only'):
    """Shift each selected transform plane by one integer per row/K group.

    ``sum-only`` changes only b+c, needing at most one vector correction.
    ``all-planes`` also permits shifts of difference planes. This is exact
    recoding, with no new rounding/clipping or claim of novel affine algebra.
    """
    if mode not in ('sum-only', 'all-planes'):
        raise ValueError('sum-only or all-planes affine mode required')
    anchor, transformed, ordinary, _, _ = aligned_source(codes, exponents, block)
    grouped = codes.reshape(*codes.shape[:2], -1, block)
    active = grouped.ne(0).any(-1)
    shifts = torch.where(active, exponents-anchor[None], 0)
    aligned = grouped.long() << shifts.clamp(0, 31)[..., None]
    bounded = (shifts <= 31).all(0) & (aligned.abs().amax((0, 3)) <= 127)
    low, high = transformed.amin(-1), transformed.amax(-1)
    offset = torch.div(low+high, 2, rounding_mode='floor')
    offset = torch.where((low >= -127) & (high <= 127), 0, offset)
    if mode == 'sum-only':
        offset = torch.stack((torch.zeros_like(offset[0]), offset[1],
                              torch.zeros_like(offset[2]), torch.zeros_like(offset[3])))
    centered = transformed-offset[..., None]
    legal = bounded & (centered.abs().amax((0, 3)) <= 127)
    a,b,c,d = grouped.unbind(0)
    direct = pair_cost(a,b)+pair_cost(b,c)+pair_cost(c,d)
    core = centered.ne(0).any(-1).sum(0)
    correction = offset.ne(0).sum(0)
    return AffinePlan(anchor, centered, offset, legal, ordinary, direct, core, correction)


def integer_oracle(source, weights, affine):
    """CPU/offline proof oracle using exact INT64 products, before scaling.

    Consumes one legal K group with source[4,M,K] and weights[3,K,N].
    The deployed correction needs only prepared weight sums times offsets.
    """
    if (source.dtype != torch.int8 or weights.dtype != torch.int8
            or source.shape[0] != 4 or weights.shape[0] != 3
            or source.shape[-1] != weights.shape[1]
            or weights.int().abs().max() > 63 or not affine.eligible.all()
            or affine.anchor.shape[-1] != 1):
        raise ValueError('one legal physical K group and W7 required')
    a,b,c = weights.long().unbind(0)
    transformed_weights = torch.stack((a,a+b+c,a-b+c,c))
    if transformed_weights.abs().max() > 127:
        raise ValueError('transformed weights exceed physical INT8')
    centered = affine.transformed[:,:,0]
    offsets = affine.offsets[:,:,0]
    core = centered @ transformed_weights
    correction = offsets[..., None]*transformed_weights.sum(1)[:,None]
    products = core+correction
    p0,p1,p2,p3 = products.unbind(0)
    numerator = torch.stack((2*p0+p1+p2,p1-p2-2*p3),dim=1)
    if (numerator % 2).any():
        raise ValueError('integer F2 numerator must be even')
    return numerator//2, core, correction


@dataclass(frozen=True)
class AffineWeights:
    centered: torch.Tensor
    offsets: torch.Tensor
    sums: torch.Tensor
    eligible: torch.Tensor
    ordinary_eligible: torch.Tensor
    block: int


def prepare_weights(codes, exponents, block=256):
    """Prepare per-column/K offsets of immutable W7 transformed weights."""
    from exact_temporal_winograd import prepare
    validated = prepare(codes, exponents, block)
    if codes.int().abs().max() > 63:
        raise ValueError('W7 original weights required by the exact FP32 bound')
    transformed = validated.transformed.reshape(4, -1, block, codes.shape[-1]).long()
    low, high = transformed.amin(2), transformed.amax(2)
    offset = torch.div(low + high, 2, rounding_mode='floor')
    offset = torch.where((low >= -127) & (high <= 127), 0, offset)
    centered = transformed - offset[:, :, None]
    allowed = centered.abs().amax((0, 2, 3)) <= 127
    return AffineWeights(centered, offset, centered.sum(2), allowed, validated.eligible, block)


def affine_weight_oracle(source_plan, prepared):
    """Offline exact product oracle, including both scalar/vector corrections.

    One K group only. Runtime input sums are vector reductions, not a GEMM.
    Returning core and corrections exposes the actual FP32 arithmetic check.
    """
    if (source_plan.anchor.shape[-1] != 1 or len(prepared.eligible) != 1
            or not source_plan.eligible.all() or not prepared.eligible.all()):
        raise ValueError('one legal affine source/weight K group required')
    left = source_plan.transformed[:, :, 0]
    right = prepared.centered[:, 0]
    source_offset = source_plan.offsets[:, :, 0]
    original_sum = left.sum(-1) + prepared.block * source_offset
    core = left @ right
    source_correction = source_offset[..., None] * prepared.sums[:, 0, None]
    weight_correction = original_sum[..., None] * prepared.offsets[:, 0, None]
    products = (core + source_correction) + weight_correction
    p0, p1, p2, p3 = products.unbind(0)
    numerator = torch.stack((2*p0+p1+p2, p1-p2-2*p3), dim=1)
    if (numerator % 2).any():
        raise ValueError('integer F2 numerator must be even')
    return numerator // 2, core, source_correction, weight_correction
