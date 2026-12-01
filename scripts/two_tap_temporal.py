"""Five-product three-tap path using a known two-tap identity plus a tail.

For y0=a*u+b*v+c*w and y1=b*u+c*v+d*w, share b*(u+v), use
(a-b)*u and (c-b)*v, then add c*w and d*w. Runtime guards preserve
existing encoded source values; there is no precision drop or candidate
GEMM. Direct fallback also reuses equal code vectors with the same weights.
Physical setup, compaction, routing and memory costs remain separate.
"""

from dataclasses import dataclass

import torch

from exact_temporal_winograd import prepare as validate_weights
from zero_aware_temporal import plane_products
from winograd_streaming import product


@dataclass(frozen=True)
class Weights:
    codes: torch.Tensor
    exponents: torch.Tensor
    shared: torch.Tensor
    eligible: torch.Tensor
    block: int


def prepare(codes, exponents, block=256):
    validate_weights(codes, exponents, block)
    shared = codes[0].int() + codes[1].int()
    eligible = shared.reshape(-1, block, codes.shape[-1]).abs().amax((1, 2)) <= 127
    return Weights(codes, exponents, shared.to(torch.int8), eligible, block)


def pair_cost(first, second):
    active = first.ne(0).any(-1)
    additional = second.ne(0).any(-1) & first.ne(second).any(-1)
    return active.int() + additional.int()


def source_plan(codes, exponents, block=256):
    if (codes.dtype != torch.int8 or codes.ndim != 3 or codes.shape[0] != 4
            or min(codes.shape) < 1 or block not in (128, 256) or codes.shape[-1] % block
            or (codes == -128).any() or exponents.dtype != torch.int32
            or exponents.shape != (*codes.shape[:2], codes.shape[-1] // block)
            or exponents.device != codes.device or (exponents.abs() > 50).any()):
        raise ValueError("four symmetric code frames with bounded physical K/scales required")
    grouped = codes.reshape(*codes.shape[:2], -1, block)
    a, b, c, d = grouped.unbind(0)
    ea, eb, ec, _ = exponents.unbind(0)
    eab, ecb = torch.minimum(ea, eb), torch.minimum(ec, eb)
    difference0 = ((a.int() << (ea - eab).clamp(0, 1)[..., None])
                   - (b.int() << (eb - eab).clamp(0, 1)[..., None]))
    difference1 = ((c.int() << (ec - ecb).clamp(0, 1)[..., None])
                   - (b.int() << (eb - ecb).clamp(0, 1)[..., None]))
    active = grouped.ne(0).any(-1)
    eligible = ((ea - eb).abs() <= 1) & ((ec - eb).abs() <= 1) & active[:3].all(0)
    eligible &= (difference0.abs().amax(-1) <= 127) & (difference1.abs().amax(-1) <= 127)
    direct = pair_cost(a, b) + pair_cost(b, c) + pair_cost(c, d)
    fast = (difference0.ne(0).any(-1).int() + difference1.ne(0).any(-1).int()
            + active[1].int() + pair_cost(c, d))
    return difference0.to(torch.int8), difference1.to(torch.int8), eab, ecb, eligible & (fast < direct), direct, fast


def paired_product(first, second, weights):
    """Share the integer dot product even when reconstruction scales differ."""
    result = torch.zeros(2, first.shape[0], weights.shape[-1], device=first.device, dtype=torch.float32)
    rows = first.ne(0).any(-1).nonzero().flatten()
    if rows.numel():
        result[0, rows] = product(first[rows][None].to(torch.bfloat16), weights[None].to(torch.bfloat16))[0]
    same = first.eq(second).all(-1)
    result[1, same] = result[0, same]
    additional = (second.ne(0).any(-1) & ~same).nonzero().flatten()
    if additional.numel():
        result[1, additional] = product(second[additional][None].to(torch.bfloat16),
                                        weights[None].to(torch.bfloat16))[0]
    return result, rows.numel() + additional.numel()


def direct_group(codes, exponents, weights, weight_exponents):
    first, count0 = paired_product(codes[0], codes[1], weights[0])
    middle, count1 = paired_product(codes[1], codes[2], weights[1])
    tail, count2 = paired_product(codes[2], codes[3], weights[2])
    first = torch.ldexp(first, exponents[:2, :, None] + weight_exponents[None, None])
    middle = torch.ldexp(middle, exponents[1:3, :, None] + weight_exponents[None, None])
    tail = torch.ldexp(tail, exponents[2:, :, None] + weight_exponents[None, None])
    return ((first + middle) + tail).transpose(0, 1), count0 + count1 + count2


def evaluate(codes, exponents, weights, *, force_direct=False, prepared_source=None, setup_budget_vectors=0):
    # A caller may reuse this plan across N windows of the SAME unchanged
    # code/exponent tensors. Only prepared weight eligibility varies with N.
    prepared_source = source_plan(codes, exponents, weights.block) if prepared_source is None else prepared_source
    difference0, difference1, eab, ecb, allowed, direct, fast = prepared_source
    if not isinstance(setup_budget_vectors, int) or setup_budget_vectors < 0:
        raise ValueError("nonnegative integer setup budget in saved-vector units required")
    if (codes.shape[-1] != weights.codes.shape[1] or weights.codes.device != codes.device
            or weights.eligible.shape != allowed.shape[-1:]):
        raise ValueError("matching encoded source and prepared K/N weights required")
    result = None
    stats = {"issued_partial_vectors": 0, "direct_reuse_partial_vectors": int(direct.sum()),
             "fast_rows_per_group": [], "direct_rows_per_group": [],
             "setup_rejected_k_groups": 0, "selected_shared_weight_planes": 0,
             "candidate_saved_vectors_before_setup": 0}
    for group in range(codes.shape[-1] // weights.block):
        first, last = group * weights.block, (group + 1) * weights.block
        selected = allowed[:, group] & weights.eligible[group]
        saving = int(torch.where(selected, direct[:, group] - fast[:, group], 0).sum())
        stats["candidate_saved_vectors_before_setup"] += saving
        if not force_direct and 0 < saving <= setup_budget_vectors:
            stats["setup_rejected_k_groups"] += 1
            selected = torch.zeros_like(selected)
        if force_direct:
            selected = torch.zeros_like(selected)
        fast_rows, direct_rows = selected.nonzero().flatten(), (~selected).nonzero().flatten()
        partial = torch.empty(codes.shape[1], 2, weights.codes.shape[-1], device=codes.device, dtype=torch.float32)
        if fast_rows.numel():
            stats["selected_shared_weight_planes"] += 1
            left = torch.stack((difference0[fast_rows, group].to(torch.int8),
                                difference1[fast_rows, group].to(torch.int8), codes[1, fast_rows, first:last]))
            right = torch.stack((weights.codes[0, first:last], weights.codes[1, first:last], weights.shared[first:last]))
            products, count = plane_products(left, right)
            weight_exponent = weights.exponents[group]
            p0 = torch.ldexp(products[0], eab[fast_rows, group, None] + weight_exponent[None])
            p1 = torch.ldexp(products[1], ecb[fast_rows, group, None] + weight_exponent[None])
            shared = torch.ldexp(products[2], exponents[1, fast_rows, group, None] + weight_exponent[None])
            tail, count_tail = paired_product(codes[2, fast_rows, first:last], codes[3, fast_rows, first:last],
                                               weights.codes[2, first:last])
            tail = torch.ldexp(tail, exponents[2:, fast_rows, group, None] + weight_exponent[None, None])
            partial[fast_rows] = torch.stack(((p0 + shared) + tail[0], (p1 + shared) + tail[1]), dim=1)
            stats["issued_partial_vectors"] += count + count_tail
        if direct_rows.numel():
            partial[direct_rows], count = direct_group(codes[:, direct_rows, first:last],
                                                       exponents[:, direct_rows, group], weights.codes[:, first:last],
                                                       weights.exponents[group])
            stats["issued_partial_vectors"] += count
        result = partial if result is None else result + partial
        stats["fast_rows_per_group"].append(fast_rows.numel())
        stats["direct_rows_per_group"].append(direct_rows.numel())
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite five-product output")
    return result, stats
