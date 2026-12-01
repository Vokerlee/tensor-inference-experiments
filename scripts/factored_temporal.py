"""Exact INT8 transform normalization before guarded four/five/direct products.

A transformed plane wider than INT8 may be divided by two only if every
integer element is even. Restore that factor before the inverse transform.
This preserves existing source codes; it is not lossy transform quantization.
Original weights are restricted to symmetric W7 and transformed weights to
INT8, so the declared inverse order stays within exact FP32 integer bounds.
Control scans, shifts, queues and extra prepared weights are not free.
"""

from dataclasses import dataclass

import torch

from exact_temporal_winograd import TemporalWeights
from two_tap_temporal import Weights as FiveWeights, evaluate as evaluate_five, source_plan
from zero_aware_temporal import plane_products


@dataclass(frozen=True)
class Weights:
    full: TemporalWeights
    five: FiveWeights

    @property
    def block(self):
        return self.full.block


def prepare(full, five):
    if (full.codes.abs().max().item() > 63 or full.block != five.block
            or not torch.equal(full.codes, five.codes)
            or not torch.equal(full.exponents, five.exponents)):
        raise ValueError("matching original W7 weights and physical blocks required")
    return Weights(full, five)


def plan(codes, exponents, block=256):
    five = source_plan(codes, exponents, block)
    grouped = codes.reshape(4, codes.shape[1], -1, block)
    active = grouped.ne(0).any(-1)
    anchor = torch.where(active, exponents, 1000).amin(0)
    anchor = torch.where(active.any(0), anchor, 0)
    offsets = torch.where(active, exponents - anchor[None], 0)
    aligned = grouped.to(torch.int64) << offsets.clamp(0, 31)[..., None]
    a, b, c, d = aligned.unbind(0)
    transformed = torch.stack((a - c, b + c, c - b, b - d))
    wide = transformed.abs().amax(-1) > 127
    divisible = transformed.bitwise_and(1).eq(0).all(-1)
    shifts = wide.to(torch.int32)
    normalized = transformed >> shifts[..., None]
    allowed = ((offsets <= 31).all(0) & (aligned.abs().amax((0, 3)) <= 127)
               & (~wide | divisible).all(0) & (normalized.abs().amax((0, 3)) <= 127))
    work = normalized.ne(0).any(-1).int().sum(0)
    return anchor, normalized.to(torch.int8), shifts, allowed, work, five


def evaluate(codes, exponents, weights, *, force_direct=False, prepared_source=None):
    anchor, transformed, shifts, allowed, work, five_plan = (
        plan(codes, exponents, weights.block) if prepared_source is None else prepared_source)
    if codes.shape[-1] != weights.full.codes.shape[1]:
        raise ValueError("matching encoded source and weight reduction required")
    result = None
    stats = {"issued_partial_vectors": 0, "direct_reuse_partial_vectors": int(five_plan[5].sum()),
             "fast_rows_per_group": [], "direct_rows_per_group": [],
             "algorithm_row_k_groups": {"four": 0, "five": 0, "direct": 0},
             "factored_four_rows": 0}
    for group in range(codes.shape[-1] // weights.block):
        first, last = group * weights.block, (group + 1) * weights.block
        five_allowed = five_plan[4][:, group] & weights.five.eligible[group]
        fallback_work = torch.where(five_allowed, five_plan[6][:, group], five_plan[5][:, group])
        selected = allowed[:, group] & weights.full.eligible[group] & (work[:, group] < fallback_work)
        if force_direct:
            selected = torch.zeros_like(selected)
        fast, fallback = selected.nonzero().flatten(), (~selected).nonzero().flatten()
        partial = torch.empty(codes.shape[1], 2, weights.full.codes.shape[-1],
                              device=codes.device, dtype=torch.float32)
        fast_count = direct_count = 0
        if fast.numel():
            values, issued = plane_products(transformed[:, fast, group],
                                            weights.full.transformed[:, first:last].to(torch.int8))
            values = torch.ldexp(values, shifts[:, fast, group, None])
            p0, p1, p2, p3 = values.unbind(0)
            numerator = torch.stack(((2 * p0 + p1) + p2, (p1 - p2) - 2 * p3), dim=1)
            partial[fast] = torch.ldexp(numerator, anchor[fast, group, None, None]
                                        + weights.full.exponents[group, None, None] - 1)
            stats["issued_partial_vectors"] += issued
            stats["algorithm_row_k_groups"]["four"] += fast.numel()
            stats["factored_four_rows"] += int(shifts[:, fast, group].ne(0).any(0).sum())
            fast_count += fast.numel()
        if fallback.numel():
            five = FiveWeights(weights.five.codes[:, first:last], weights.five.exponents[group:group + 1],
                               weights.five.shared[first:last], weights.five.eligible[group:group + 1], weights.block)
            current_plan = tuple(item[fallback, group:group + 1] for item in five_plan)
            value, count = evaluate_five(codes[:, fallback, first:last], exponents[:, fallback, group:group + 1],
                                         five, force_direct=force_direct, prepared_source=current_plan)
            partial[fallback] = value
            faster, direct = sum(count["fast_rows_per_group"]), sum(count["direct_rows_per_group"])
            fast_count += faster
            direct_count += direct
            stats["algorithm_row_k_groups"]["five"] += faster
            stats["algorithm_row_k_groups"]["direct"] += direct
            stats["issued_partial_vectors"] += count["issued_partial_vectors"]
        result = partial if result is None else result + partial
        stats["fast_rows_per_group"].append(fast_count)
        stats["direct_rows_per_group"].append(direct_count)
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite factored transform output")
    return result, stats
