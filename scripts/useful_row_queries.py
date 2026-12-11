"""Deterministic residual-completion queries and explicit paid reuse scenarios.

All finite norms/gates below are FP64 opportunity diagnostics. Integer metadata
bounds have a separate exact algebraic witness; this does not certify actual
served device kernels or outward finite evaluation of the complete gate.
"""

from fractions import Fraction
import math

import numpy as np


CAPS = ('range_integer_l1', 'residual_integer_l1', 'residual_gershgorin',
        'residual_spectral_oracle', 'maximum_error_oracle', 'exact_error_oracle')
ORDERS = ('capture_order', 'descending_source_norm', 'query_gain_oracle')
BUDGETS = (.005, .01, .02, .05)


def operator_bound(reduction, exponents, integer_column_l1):
    """||W||2² <= ||W||1 ||W||inf, using authenticated W8 code metadata."""
    if len(exponents) != math.ceil(reduction / 256) or integer_column_l1 < 0:
        raise ValueError('Matching K256 scale metadata and nonnegative code bound required')
    scales = [Fraction(2) ** int(e) for e in exponents]
    column = integer_column_l1 * max(scales)
    row = sum(min(256, reduction - 256 * g) * 127 * scale for g, scale in enumerate(scales))
    return column * row


def caps(error_squared, residual_squared, range_squared, gamma_l1, gamma_gersh, gamma_spectral):
    if (error_squared.shape != residual_squared.shape or error_squared.shape != range_squared.shape
            or min(gamma_l1, gamma_gersh, gamma_spectral) < 0):
        raise ValueError('Matching row metrics and nonnegative weight metadata required')
    return np.stack((range_squared * float(gamma_l1), residual_squared * float(gamma_l1),
        residual_squared * gamma_gersh, residual_squared * gamma_spectral,
        np.broadcast_to(error_squared.max(axis=-1, keepdims=True), error_squared.shape), error_squared), axis=1)


def prefixes(error, reference, upper, source_norm):
    """Save all query prefixes; true-gain ordering is an explicitly unpaid oracle."""
    modes, rows = error.shape
    if reference.shape != (rows,) or upper.shape != (modes, len(CAPS), rows):
        raise ValueError('Matching finite row metrics required')
    assert np.isfinite(upper).all() and np.isfinite(error).all() and np.isfinite(reference).all()
    # This is an observed-data check only, not a proof of a finite native cap.
    assert np.all(upper >= error[:, None] * (1 - 1e-12))
    shape = (modes, len(CAPS), len(ORDERS), len(BUDGETS), rows + 1)
    u = np.empty(shape); lower = np.empty(shape)
    orders = np.empty(shape[:-1] + (rows,), dtype=np.int16)
    selected = np.empty(shape[:-1] + (2, rows + 1), dtype=bool)
    for mode in range(modes):
        for cap in range(len(CAPS)):
            total = upper[mode, cap].sum()
            for order in range(len(ORDERS)):
                for b, tolerance in enumerate(BUDGETS):
                    gain = upper[mode, cap] - error[mode] + tolerance ** 2 * reference
                    if order == 0:
                        permutation = np.arange(rows)
                    elif order == 1:
                        permutation = np.argsort(-source_norm, kind='stable')
                    else:
                        # At equal gain, prefer positive reference energy.
                        # Otherwise a zero/zero queried prefix can miss a
                        # feasible equal-cardinality positive-denominator set.
                        permutation = np.lexsort((np.arange(rows), -(reference > 0).astype(np.int8), -gain))
                    key = (mode, cap, order, b)
                    orders[key] = permutation
                    u[key] = total - np.r_[0., np.cumsum((upper[mode, cap] - error[mode])[permutation])]
                    lower[key] = np.r_[0., np.cumsum(reference[permutation])]
                    # Enforce the algebraic endpoint without subtractive cancellation.
                    u[key][-1] = error[mode].sum()
                    for denominator in range(2):
                        y = lower[key] if denominator == 0 else reference.sum()
                        selected[key + (denominator,)] = (y > 0) & (u[key] <= tolerance ** 2 * y)
    return dict(upper_by_prefix=u, lower_by_prefix=lower, orders=orders, accepted_by_prefix=selected)


def resource_plan(shape, full_rows):
    m, k, n = shape
    if min(shape) < 1 or full_rows is not None and (full_rows < m or full_rows % m):
        raise ValueError('Positive dimensions and complete groups required')
    scope = m if full_rows is None else full_rows
    high_k, low_k, panels = math.ceil(k / 128), math.ceil(k / 256), math.ceil(n / 128)
    ratio = low_k / high_k
    # Largest integer q whose accepted issue-only price is STRICTLY below1.
    profitable = [q for q in range(1, m) if ratio + q / m < 1]
    cutoff = max(profitable, default=0)
    if not cutoff:
        raise ValueError('No paid paired-row query has an issue-only opportunity')
    queries = [1, min(cutoff, math.ceil(m / 8)), min(cutoff, math.ceil(m / 4)), cutoff]
    return dict(shape=list(shape), full_rows=full_rows, scope_rows=scope,
        groups=scope // m, high_k=high_k, low_k=low_k, panels=panels,
        ratio=ratio, queries=queries, baseline_issues=m * high_k * panels,
        weight_bf16_view_bytes=2 * n * k, original_scope_verified=full_rows is not None,
        programming_model='two predeclared paired-query passes, then high/low completion; one K-tile PE context')


def paid_costs(plan, accepted):
    """Fixed query batches; no free adaptive sequence of coefficient reloads."""
    m, k, n = plan['shape']; groups = plan['groups']; ratio = plan['ratio']
    q = np.asarray(plan['queries'])
    if accepted.shape[-1] != len(q):
        raise ValueError('Last decision dimension must enumerate query batches')
    kh, kl, p = plan['high_k'], plan['low_k'], plan['panels']
    issued = np.where(accepted, (m * kl + q * kh) * p, (m * kh + q * kl) * p)
    issue = issued / plan['baseline_issues']
    # Both query versions are cached. Completion needs one format in a
    # homogeneous call, two in a mixed call; baseline owns one high W pass.
    w = plan['weight_bf16_view_bytes']
    pe = np.broadcast_to([2 * w / groups, (3 if groups > 1 else 2) * w / groups], accepted.shape + (2,)).copy()
    kh, kl, p = plan['high_k'], plan['low_k'], plan['panels']
    low_setups = np.where(accepted, 2 * kl, kh + kl) * p / groups
    high_setups = (kh + 2 * kl) * p / groups + np.zeros_like(accepted, dtype=float) if groups > 1 else low_setups
    setups = np.stack((low_setups, high_setups), axis=-1)
    lhs_bytes = issued * 256
    fp32_returns = issued * 512
    source_bytes = k * (3 * q + (m - q) * np.where(accepted, 1, 2))
    selected_scope_rows = np.asarray(q * groups)
    general = 3 * scope_k(plan) + 3 * n * k + 4 * plan['scope_rows'] * n + 8 * selected_scope_rows * n + 64 * plan['scope_rows']
    arguments = 3 * m * k + 256 * k
    # Query outputs spill panel by panel into general SRAM; do not require
    # all selected rows * full N to fit in the2MiB result buffer at once.
    result = np.maximum(2 * selected_scope_rows * 128 * 4, plan['scope_rows'] * 128 * 4)
    legal = (arguments <= 2 * 1024 ** 2) & (result <= 2 * 1024 ** 2) & (general <= 64 * 1024 ** 2)
    return dict(issue_cost=issue, extra_pe_program_bytes=pe, extra_tile_setups=setups,
                lhs_issue_bytes=lhs_bytes, fp32_return_bytes=fp32_returns,
                general_to_argument_source_bytes=source_bytes,
                general_reservation_bytes=general, argument_reservation_bytes=arguments,
                result_reservation_bytes=result, capacity_legal=legal,
                source_quantization_elements=m * k, source_norm_elements=2 * m * k,
                source_quantization_read_bytes=2 * m * k, candidate_write_bytes=m * k)


def scope_k(plan):
    return plan['scope_rows'] * plan['shape'][1]
