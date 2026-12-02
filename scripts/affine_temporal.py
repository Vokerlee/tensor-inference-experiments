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
    aligned_maxima: torch.Tensor
    source_sums: torch.Tensor
    centered_maxima: torch.Tensor
    transformed_maxima: torch.Tensor
    original_core_vectors: torch.Tensor


def plan(codes, exponents, block=256, *, mode="sum-only", require_original_int8=True):
    """Shift each selected transform plane by one integer per row/K group.

    ``sum-only`` changes only b+c, needing at most one vector correction.
    ``all-planes`` also permits shifts of difference planes. This is exact
    recoding, with no new rounding/clipping or claim of novel affine algebra.
    """
    if mode not in ("sum-only", "all-planes"):
        raise ValueError("sum-only or all-planes affine mode required")
    anchor, transformed, ordinary, _, original_core = aligned_source(codes, exponents, block)
    grouped = codes.reshape(*codes.shape[:2], -1, block)
    active = grouped.ne(0).any(-1)
    shifts = torch.where(active, exponents - anchor[None], 0)
    aligned = grouped.long() << shifts.clamp(0, 31)[..., None]
    bounded = (shifts <= 31).all(0)
    aligned_maxima = aligned.abs().amax(-1)
    if require_original_int8:
        bounded &= aligned_maxima.amax(0) <= 127
    low, high = transformed.amin(-1), transformed.amax(-1)
    offset = torch.div(low + high, 2, rounding_mode="floor")
    offset = torch.where((low >= -127) & (high <= 127), 0, offset)
    if mode == "sum-only":
        offset = torch.stack(
            (
                torch.zeros_like(offset[0]),
                offset[1],
                torch.zeros_like(offset[2]),
                torch.zeros_like(offset[3]),
            )
        )
    centered = transformed - offset[..., None]
    legal = bounded & (centered.abs().amax((0, 3)) <= 127)
    a, b, c, d = grouped.unbind(0)
    direct = pair_cost(a, b) + pair_cost(b, c) + pair_cost(c, d)
    core = centered.ne(0).any(-1).sum(0)
    correction = offset.ne(0).sum(0)
    return AffinePlan(
        anchor,
        centered,
        offset,
        legal,
        ordinary,
        direct,
        core,
        correction,
        aligned_maxima,
        transformed.sum(-1),
        torch.maximum((low - offset).abs(), (high - offset).abs()),
        torch.maximum(low.abs(), high.abs()),
        original_core,
    )


def integer_oracle(source, weights, affine):
    """CPU/offline proof oracle using exact INT64 products, before scaling.

    Consumes one legal K group with source[4,M,K] and weights[3,K,N].
    The deployed correction needs only prepared weight sums times offsets.
    """
    if (
        source.dtype != torch.int8
        or weights.dtype != torch.int8
        or source.shape[0] != 4
        or weights.shape[0] != 3
        or source.shape[-1] != weights.shape[1]
        or weights.int().abs().max() > 63
        or not affine.eligible.all()
        or affine.anchor.shape[-1] != 1
    ):
        raise ValueError("one legal physical K group and W7 required")
    a, b, c = weights.long().unbind(0)
    transformed_weights = torch.stack((a, a + b + c, a - b + c, c))
    if transformed_weights.abs().max() > 127:
        raise ValueError("transformed weights exceed physical INT8")
    centered = affine.transformed[:, :, 0]
    offsets = affine.offsets[:, :, 0]
    core = centered @ transformed_weights
    correction = offsets[..., None] * transformed_weights.sum(1)[:, None]
    products = core + correction
    p0, p1, p2, p3 = products.unbind(0)
    numerator = torch.stack((2 * p0 + p1 + p2, p1 - p2 - 2 * p3), dim=1)
    if (numerator % 2).any():
        raise ValueError("integer F2 numerator must be even")
    return numerator // 2, core, correction


@dataclass(frozen=True)
class AffineWeights:
    centered: torch.Tensor
    offsets: torch.Tensor
    sums: torch.Tensor
    eligible: torch.Tensor
    ordinary_eligible: torch.Tensor
    block: int
    original_l1_max: torch.Tensor
    transformed_l1_max: torch.Tensor
    centered_l1_max: torch.Tensor


def prepare_weights(codes, exponents, block=256):
    """Prepare per-column/K offsets of immutable W7 transformed weights."""
    from exact_temporal_winograd import prepare

    validated = prepare(codes, exponents, block)
    if codes.int().abs().max() > 63:
        raise ValueError("W7 original weights required by the exact FP32 bound")
    transformed = validated.transformed.reshape(4, -1, block, codes.shape[-1]).long()
    low, high = transformed.amin(2), transformed.amax(2)
    offset = torch.div(low + high, 2, rounding_mode="floor")
    offset = torch.where((low >= -127) & (high <= 127), 0, offset)
    centered = transformed - offset[:, :, None]
    allowed = centered.abs().amax((0, 2, 3)) <= 127
    original = codes.reshape(3, -1, block, codes.shape[-1]).long()
    return AffineWeights(
        centered,
        offset,
        centered.sum(2),
        allowed,
        validated.eligible,
        block,
        original.abs().sum(2).amax(-1),
        transformed.abs().sum(2).amax(-1),
        centered.abs().sum(2).amax(-1),
    )


def affine_weight_oracle(source_plan, prepared):
    """Offline exact product oracle, including both scalar/vector corrections.

    One K group only. Runtime input sums are vector reductions, not a GEMM.
    Returning core and corrections exposes the actual FP32 arithmetic check.
    """
    if (
        source_plan.anchor.shape[-1] != 1
        or len(prepared.eligible) != 1
        or not source_plan.eligible.all()
        or not prepared.eligible.all()
    ):
        raise ValueError("one legal affine source/weight K group required")
    left = source_plan.transformed[:, :, 0]
    right = prepared.centered[:, 0]
    source_offset = source_plan.offsets[:, :, 0]
    original_sum = left.sum(-1) + prepared.block * source_offset
    core = left @ right
    source_correction = source_offset[..., None] * prepared.sums[:, 0, None]
    weight_correction = original_sum[..., None] * prepared.offsets[:, 0, None]
    products = (core + source_correction) + weight_correction
    p0, p1, p2, p3 = products.unbind(0)
    numerator = torch.stack((2 * p0 + p1 + p2, p1 - p2 - 2 * p3), dim=1)
    if (numerator % 2).any():
        raise ValueError("integer F2 numerator must be even")
    return numerator // 2, core, source_correction, weight_correction


def exact_fp32_mask(source_plan, prepared):
    """Sufficient scalar bounds for all integer products/additions in FP32.

    This permits wider scale-aligned originals while every *issued* operand
    remains INT8. It also checks the direct path, so equality is to its FP32
    per-K result, not only to an exact mathematical convolution. Source and
    weight exponents are already restricted to[-50,50] by their validators.
    No output product is computed to make this decision.
    """
    offsets = source_plan.offsets
    core_bound = source_plan.centered_maxima * prepared.centered_l1_max[:, None]
    source_correction = offsets.abs() * prepared.sums.abs().amax(-1)[:, None]
    input_sums = source_plan.source_sums
    weight_correction = input_sums.abs() * prepared.offsets.abs().amax(-1)[:, None]
    product_bound = (
        source_plan.transformed_maxima * prepared.transformed_l1_max[:, None]
    )
    direct_bound = torch.stack(
        [
            (
                source_plan.aligned_maxima[index : index + 3]
                * prepared.original_l1_max[:, None]
            ).sum(0)
            for index in range(2)
        ]
    )
    first_numerator = 2 * product_bound[0] + product_bound[1] + product_bound[2]
    second_numerator = product_bound[1] + product_bound[2] + 2 * product_bound[3]
    limit = 1 << 24
    return (
        source_plan.eligible
        & prepared.eligible[None]
        & ((core_bound + source_correction) <= limit).all(0)
        & (weight_correction <= limit).all(0)
        & (product_bound <= limit).all(0)
        & (direct_bound <= limit).all(0)
        & (first_numerator <= limit)
        & (second_numerator <= limit)
    )
