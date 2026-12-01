"""Zero-aware exact temporal paths; guard never requires a comparison GEMM.

The reference actually compacts active rows for each product. This proves
the numerical/product-count contract, not the cost of hardware queues,
compaction, weight changes or mode switching.
"""

import torch

from temporal_source_screen import aligned_source
from winograd_streaming import product


def plane_products(left, right):
    result = torch.zeros(left.shape[0], left.shape[1], right.shape[-1],
                         dtype=torch.float32, device=left.device)
    issued = 0
    for plane in range(left.shape[0]):
        rows = left[plane].ne(0).any(-1).nonzero().flatten()
        if rows.numel():
            result[plane, rows] = product(left[plane, rows][None].to(torch.bfloat16),
                                          right[plane][None].to(torch.bfloat16))[0]
            issued += rows.numel()
    return result, issued


def direct_one(codes, exponents, weights):
    result = None
    issued = 0
    for group in range(codes.shape[-1] // weights.block):
        first, last = group * weights.block, (group + 1) * weights.block
        values, count = plane_products(codes[:, :, first:last], weights.codes[:, first:last])
        values = torch.ldexp(values, exponents[:, :, group, None] + weights.exponents[group, None, None])
        partial = (values[0] + values[1]) + values[2]
        result = partial if result is None else result + partial
        issued += count
    return result, issued


def evaluate(codes, exponents, weights, *, force_direct=False, fast_allowed=None):
    anchor, transformed, eligible, direct_work, fast_work = aligned_source(codes, exponents, weights.block)
    if codes.shape[-1] != weights.codes.shape[1] or weights.codes.shape[-1] > 128:
        raise ValueError("matching physical temporal K/N window required")
    if fast_allowed is not None and (fast_allowed.shape != eligible.shape
                                     or fast_allowed.dtype != torch.bool
                                     or fast_allowed.device != codes.device):
        raise ValueError("matching boolean row/K fast-path permission required")
    result = None
    stats = {"issued_partial_vectors": 0, "fast_rows_per_group": [], "direct_rows_per_group": []}
    for group in range(codes.shape[-1] // weights.block):
        first, last = group * weights.block, (group + 1) * weights.block
        selected = eligible[:, group] & weights.eligible[group] & (fast_work[:, group] < direct_work[:, group])
        if fast_allowed is not None:
            selected &= fast_allowed[:, group]
        if force_direct:
            selected = torch.zeros_like(selected)
        fast, direct = selected.nonzero().flatten(), (~selected).nonzero().flatten()
        partial = torch.empty(codes.shape[1], 2, weights.codes.shape[-1],
                              dtype=torch.float32, device=codes.device)
        if fast.numel():
            values, issued = plane_products(transformed[:, fast, group].to(torch.int8),
                                            weights.transformed[:, first:last].to(torch.int8))
            p0, p1, p2, p3 = values.unbind(0)
            numerator = torch.stack((2 * p0 + p1 + p2, p1 - p2 - 2 * p3), dim=1)
            partial[fast] = torch.ldexp(numerator, anchor[fast, group, None, None]
                                        + weights.exponents[group, None, None] - 1)
            stats["issued_partial_vectors"] += issued
        if direct.numel():
            for output in range(2):
                values, issued = plane_products(codes[output:output + 3, direct, first:last],
                                                weights.codes[:, first:last])
                values = torch.ldexp(values, exponents[output:output + 3, direct, group, None]
                                      + weights.exponents[group, None, None])
                partial[direct, output] = (values[0] + values[1]) + values[2]
                stats["issued_partial_vectors"] += issued
        result = partial if result is None else result + partial
        stats["fast_rows_per_group"].append(fast.numel())
        stats["direct_rows_per_group"].append(direct.numel())
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite zero-aware temporal product")
    return result, stats
