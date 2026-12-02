"""Execute exact affine four-product / ordinary four / five / direct selection.

Physical products use the selected existing backend. No product oracle chooses
an execution mode. Cost hints are abstract vector-equivalent quantities, not
measurements of target-chip energy. Prepared tensor copies remain explicit.
"""

from dataclasses import dataclass, replace
import math

import torch

from affine_temporal import AffineWeights, exact_fp32_mask, plan, prepare_weights
from two_tap_temporal import Weights as FiveWeights, evaluate as evaluate_five
from two_tap_temporal import prepare as prepare_five, source_plan as five_plan
from zero_aware_temporal import plane_products


@dataclass(frozen=True)
class Weights:
    five: FiveWeights
    affine: AffineWeights

    @property
    def codes(self):
        return self.five.codes

    @property
    def exponents(self):
        return self.five.exponents

    @property
    def block(self):
        return self.five.block


def prepare(codes, exponents, block=256):
    prepared = prepare_weights(codes, exponents, block)
    # Wide invalid groups remain guarded; their byte containers are never used.
    prepared = replace(
        prepared,
        centered=prepared.centered.to(torch.int8),
        offsets=prepared.offsets.to(torch.int16),
        sums=prepared.sums.to(torch.int32),
        original_l1_max=prepared.original_l1_max.to(torch.int32),
        transformed_l1_max=prepared.transformed_l1_max.to(torch.int32),
        centered_l1_max=prepared.centered_l1_max.to(torch.int32),
    )
    return Weights(prepare_five(codes, exponents, block), prepared)


@dataclass(frozen=True)
class SourcePlans:
    codes: torch.Tensor
    exponents: torch.Tensor
    affine: object
    five: tuple


def prepare_source(codes, exponents, block=256):
    """Share immutable current source statistics across compatible N windows."""
    return SourcePlans(
        codes,
        exponents,
        plan(codes, exponents, block, mode="all-planes", require_original_int8=False),
        five_plan(codes, exponents, block),
    )


def validate_costs(setup_budget_vectors, vector_update_cost):
    if (
        not isinstance(setup_budget_vectors, int)
        or isinstance(setup_budget_vectors, bool)
        or setup_budget_vectors < 0
        or isinstance(vector_update_cost, bool)
        or not math.isfinite(vector_update_cost)
        or vector_update_cost < 0
    ):
        raise ValueError(
            "nonnegative setup budget and finite vector-equivalent update cost required"
        )


def evaluate(
    codes,
    exponents,
    weights,
    *,
    force_direct=False,
    prepared_source=None,
    setup_budget_vectors=0,
    vector_update_cost=0.0,
    epilogue="fp32",
):
    validate_costs(setup_budget_vectors, vector_update_cost)
    if epilogue not in ("fp32", "int32"):
        raise ValueError("FP32 or INT32 affine epilogue required")
    source = (
        prepare_source(codes, exponents, weights.block)
        if prepared_source is None
        else prepared_source
    )
    if source.codes is not codes or source.exponents is not exponents:
        raise ValueError("prepared plans borrow the same unchanged input tensors")
    if (
        codes.shape[-1] != weights.codes.shape[1]
        or codes.device != weights.codes.device
    ):
        raise ValueError(
            "matching source and receiving weight geometry/device required"
        )
    current, five = source.affine, source.five
    ordinary_core = current.original_core_vectors
    direct = five[5]
    ordinary_allowed = (
        current.ordinary_eligible & weights.affine.ordinary_eligible[None]
    )
    ordinary_work = torch.where(ordinary_allowed, ordinary_core, direct)
    five_work = torch.where(five[4] & weights.five.eligible[None], five[6], direct)
    baseline = torch.minimum(direct, torch.minimum(ordinary_work, five_work))
    strict = current.aligned_maxima.amax(0) <= 127
    shortcut = (
        strict
        if epilogue == "int32"
        else strict & weights.affine.original_int7_groups[None]
    )
    admissible = current.eligible & (
        shortcut | exact_fp32_mask(current, weights.affine)
    )
    source_corrections = current.offsets.ne(0).sum(0)
    weight_corrections = (
        current.source_sums.ne(0) & weights.affine.offsets.ne(0).any(-1)[:, None]
    ).sum(0)
    corrections = source_corrections + weight_corrections
    potential = (
        admissible & weights.affine.eligible[None] & (current.core_vectors < baseline)
    )
    saving = baseline - current.core_vectors
    positive = saving.double() - vector_update_cost * corrections.double()
    selected = potential & (positive > 0)
    stats = {
        "issued_partial_vectors": 0,
        "direct_reuse_partial_vectors": int(direct.sum()),
        "strong_union_partial_vectors": int(baseline.sum()),
        "affine_correction_vector_updates": 0,
        "affine_weight_correction_vector_updates": 0,
        "affine_saved_vectors_before_cost": int(
            torch.where(potential, saving, 0).sum()
        ),
        "affine_setup_rejected_k_groups": 0,
        "affine_selected_rows": 0,
        "ordinary_four_selected_rows": 0,
        "fast_rows_per_group": [],
        "direct_rows_per_group": [],
        "affine_net_saved_vector_equivalents": 0.0,
        "integer_epilogue_rows": 0,
        "integer_core_conversion_values": 0,
        "integer_output_conversion_values": 0,
    }
    result = None
    for group in range(codes.shape[-1] // weights.block):
        allowed = selected[:, group]
        net = float(torch.where(allowed, positive[:, group], 0).sum())
        if net <= setup_budget_vectors:
            if allowed.any():
                stats["affine_setup_rejected_k_groups"] += 1
            allowed = torch.zeros_like(allowed)
        if force_direct:
            allowed = torch.zeros_like(allowed)
        ordinary = (
            ordinary_allowed[:, group]
            & (
                ordinary_work[:, group]
                < torch.minimum(direct[:, group], five_work[:, group])
            )
            & ~allowed
        )
        if force_direct:
            ordinary = torch.zeros_like(ordinary)
        fast_rows = (allowed | ordinary).nonzero().flatten()
        remaining = (~(allowed | ordinary)).nonzero().flatten()
        first, last = group * weights.block, (group + 1) * weights.block
        partial = torch.empty(
            codes.shape[1],
            2,
            weights.codes.shape[-1],
            dtype=torch.float32,
            device=codes.device,
        )
        if fast_rows.numel():
            left = current.transformed[:, fast_rows, group].to(torch.int8)
            right = weights.affine.centered[:, group]
            products, issued = plane_products(left, right)
            stats["issued_partial_vectors"] += issued
            arithmetic_dtype = torch.int32 if epilogue == "int32" else torch.float32
            if epilogue == "int32":
                # Each issued INT8 core dot is an exact FP32 integer <2**24.
                # Strict A8/W8 corrections and inverse prefixes fit INT32;
                # wider rows were admitted only by the explicit FP32 bounds.
                products = products.to(torch.int32)
                stats["integer_epilogue_rows"] += fast_rows.numel()
                stats["integer_core_conversion_values"] += products.numel()
            offsets = current.offsets[:, fast_rows, group]
            sums = current.source_sums[:, fast_rows, group]
            for plane in range(4):
                rows = offsets[plane].ne(0).nonzero().flatten()
                if rows.numel():
                    products[plane, rows] += offsets[plane, rows, None].to(
                        arithmetic_dtype
                    ) * weights.affine.sums[plane, group, None].to(arithmetic_dtype)
                    stats["affine_correction_vector_updates"] += rows.numel()
                if weights.affine.offsets[plane, group].ne(0).any():
                    rows = sums[plane].ne(0).nonzero().flatten()
                    if rows.numel():
                        products[plane, rows] += sums[plane, rows, None].to(
                            arithmetic_dtype
                        ) * weights.affine.offsets[plane, group, None].to(
                            arithmetic_dtype
                        )
                        stats["affine_weight_correction_vector_updates"] += rows.numel()
            p0, p1, p2, p3 = products.unbind(0)
            numerator = torch.stack((2 * p0 + p1 + p2, p1 - p2 - 2 * p3), dim=1)
            if epilogue == "int32":
                # The exact F2 inverse numerator is even, including negatives.
                numerator = torch.div(numerator, 2, rounding_mode="trunc").float()
                stats["integer_output_conversion_values"] += numerator.numel()
            partial[fast_rows] = torch.ldexp(
                numerator,
                current.anchor[fast_rows, group, None, None]
                + weights.exponents[group, None, None]
                - (1 if epilogue == "fp32" else 0),
            )
        if remaining.numel():
            receiving = FiveWeights(
                weights.codes[:, first:last],
                weights.exponents[group : group + 1],
                weights.five.shared[first:last],
                weights.five.eligible[group : group + 1],
                weights.block,
            )
            borrowed = tuple(tensor[remaining, group : group + 1] for tensor in five)
            fallback, counters = evaluate_five(
                codes[:, remaining, first:last],
                exponents[:, remaining, group : group + 1],
                receiving,
                force_direct=force_direct,
                prepared_source=borrowed,
            )
            partial[remaining] = fallback
            stats["issued_partial_vectors"] += counters["issued_partial_vectors"]
            fallback_fast = sum(counters["fast_rows_per_group"])
        else:
            fallback_fast = 0
        stats["affine_selected_rows"] += int(allowed.sum())
        stats["ordinary_four_selected_rows"] += int(ordinary.sum())
        stats["fast_rows_per_group"].append(fast_rows.numel() + fallback_fast)
        stats["direct_rows_per_group"].append(
            codes.shape[1] - fast_rows.numel() - fallback_fast
        )
        if allowed.any():
            stats["affine_net_saved_vector_equivalents"] += (
                float(torch.where(allowed, positive[:, group], 0).sum())
                - setup_budget_vectors
            )
        result = partial if result is None else result + partial
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite affine temporal result")
    return result, stats
