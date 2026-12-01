"""Capped scalar-vector overflow correction around an exact INT8 transform.

The baseline is the existing factor/five/direct minimum. A selected four-
product path clips transformed source codes and corrects at most eight
coordinates with scalar-times-weight-row operations, never another GEMM.
W7 originals, INT8 transformed weights, source exponent span <=1 and K<=256
bound every stated FP32 inverse intermediate below 2**24. Use prepare_weights
for the W7 precondition. This is a numerical oracle, not measured hardware.
"""

from dataclasses import dataclass

import torch

from common_weight_scale import slice_weights
from factored_temporal import evaluate as evaluate_baseline, plan as factor_plan, prepare as prepare_weights
from temporal_source_screen import aligned_source
from zero_aware_temporal import plane_products


@dataclass(frozen=True)
class SourcePlan:
    baseline: tuple
    anchor: torch.Tensor
    clipped: torch.Tensor
    residual: torch.Tensor
    allowed: torch.Tensor
    exceptions: torch.Tensor
    work: torch.Tensor


def plan(codes, exponents, block=256):
    baseline = factor_plan(codes, exponents, block)
    anchor, transformed, _, _, work = aligned_source(codes, exponents, block)
    active = codes.reshape(4, codes.shape[1], -1, block).ne(0).any(-1)
    shifts = torch.where(active, exponents - anchor[None], 0)
    clipped = transformed.clamp(-127, 127)
    residual = transformed - clipped
    return SourcePlan(baseline, anchor, clipped.to(torch.int8), residual, shifts.le(1).all(0),
                      residual.ne(0).sum((0, 3)), work)


def subset_baseline(prepared, rows, group):
    anchor, transformed, shifts, allowed, work, five = prepared
    return (anchor[rows, group:group + 1], transformed[:, rows, group:group + 1],
            shifts[:, rows, group:group + 1], allowed[rows, group:group + 1], work[rows, group:group + 1],
            tuple(item[rows, group:group + 1] for item in five))


def select(source, weights, group, *, cap=2, capacity_guard=True):
    """Return selected/candidate masks and the strong exact baseline work."""
    if not isinstance(cap, int) or isinstance(cap, bool) or not 0 <= cap <= 8:
        raise ValueError('bounded correction cap0..8 required by the FP32 exactness contract')
    five = source.baseline[5]
    five_allowed = five[4][:, group] & weights.five.eligible[group]
    fallback_work = torch.where(five_allowed, five[6][:, group], five[5][:, group])
    factor_allowed = source.baseline[3][:, group] & weights.full.eligible[group]
    baseline_work = torch.where(factor_allowed, torch.minimum(source.baseline[4][:, group], fallback_work), fallback_work)
    exceptions = source.exceptions[:, group]
    selected = (source.allowed[:, group] & weights.full.eligible[group] & exceptions.gt(0)
            & exceptions.le(cap) & source.work[:, group].lt(baseline_work))
    candidate = selected.clone()
    if capacity_guard:
        selected &= (baseline_work - source.work[:, group]) * 256 > exceptions * 132
    return selected, candidate, baseline_work


def evaluate(codes, exponents, weights, *, cap=2, capacity_guard=True, force_direct=False, prepared_source=None):
    if not isinstance(cap, int) or isinstance(cap, bool) or not 0 <= cap <= 8:
        raise ValueError('bounded correction cap0..8 required by the FP32 exactness contract')
    source = plan(codes, exponents, weights.block) if prepared_source is None else prepared_source
    if codes.shape[-1] != weights.codes.shape[1]:
        raise ValueError('matching source and weight reduction required')
    result = None
    stats = {'issued_partial_vectors': 0, 'direct_reuse_partial_vectors': int(source.baseline[5][5].sum()),
             'baseline_selected_partial_vectors': 0, 'fast_rows_per_group': [], 'direct_rows_per_group': [],
             'algorithm_row_k_groups': {'four': 0, 'five': 0, 'direct': 0}, 'factored_four_rows': 0,
             'candidate_corrected_row_k_groups': 0, 'selected_corrected_row_k_groups': 0,
             'capacity_rejected_row_k_groups': 0, 'corrected_coordinates': 0,
             'sparse_weight_row_capacity_bytes': 0, 'exception_payload_bytes': 0,
             'correction_scalar_multiplications': 0, 'correction_scalar_additions': 0,
             'software_correction_slots': 0}
    for group in range(codes.shape[-1] // weights.block):
        first, last = group * weights.block, (group + 1) * weights.block
        selected, candidate, baseline_work = select(source, weights, group, cap=cap, capacity_guard=capacity_guard)
        stats['baseline_selected_partial_vectors'] += int(baseline_work.sum())
        stats['candidate_corrected_row_k_groups'] += int(candidate.sum())
        stats['capacity_rejected_row_k_groups'] += int((candidate & ~selected).sum())
        exceptions = source.exceptions[:, group]
        if force_direct:
            selected = torch.zeros_like(selected)
        fast, fallback = selected.nonzero().flatten(), (~selected).nonzero().flatten()
        partial = torch.empty(codes.shape[1], 2, weights.codes.shape[-1], device=codes.device, dtype=torch.float32)
        fast_rows = direct_rows = 0
        if fast.numel():
            right = weights.full.transformed[:, first:last].to(torch.int8)
            products, issued = plane_products(source.clipped[:, fast, group], right)
            residual = source.residual[:, fast, group]
            for plane in range(4):
                indices = residual[plane].abs().topk(cap, dim=-1).indices
                values = residual[plane].gather(-1, indices).float()
                coefficients = right[plane][indices].float()
                # Explicit scalar-vector correction; this is not a matrix product.
                products[plane] += (values[..., None] * coefficients).sum(1)
            p0, p1, p2, p3 = products.unbind(0)
            numerator = torch.stack(((2 * p0 + p1) + p2, (p1 - p2) - 2 * p3), dim=1)
            partial[fast] = torch.ldexp(numerator, source.anchor[fast, group, None, None]
                                        + weights.exponents[group, None, None] - 1)
            count = int(exceptions[fast].sum())
            stats['issued_partial_vectors'] += issued
            stats['selected_corrected_row_k_groups'] += fast.numel()
            stats['algorithm_row_k_groups']['four'] += fast.numel()
            stats['corrected_coordinates'] += count
            stats['sparse_weight_row_capacity_bytes'] += count * 128
            stats['exception_payload_bytes'] += count * 4
            stats['correction_scalar_multiplications'] += count * weights.codes.shape[-1]
            stats['correction_scalar_additions'] += count * weights.codes.shape[-1]
            stats['software_correction_slots'] += 4 * cap * fast.numel()
            fast_rows += fast.numel()
        if fallback.numel():
            value, current = evaluate_baseline(codes[:, fallback, first:last], exponents[:, fallback, group:group + 1],
                                               slice_weights(weights, group), force_direct=force_direct,
                                               prepared_source=subset_baseline(source.baseline, fallback, group))
            partial[fallback] = value
            stats['issued_partial_vectors'] += current['issued_partial_vectors']
            stats['factored_four_rows'] += current['factored_four_rows']
            for label, count in current['algorithm_row_k_groups'].items():
                stats['algorithm_row_k_groups'][label] += count
            fast_rows += sum(current['fast_rows_per_group'])
            direct_rows += sum(current['direct_rows_per_group'])
        stats['fast_rows_per_group'].append(fast_rows)
        stats['direct_rows_per_group'].append(direct_rows)
        result = partial if result is None else result + partial
    if not torch.isfinite(result).all():
        raise ValueError('nonfinite corrected output')
    return result, stats
