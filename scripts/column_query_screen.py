"""Useful N128 output queries with explicit common-set programming scenarios.

These are saved FP64 opportunity controls, not outward-certified native gates.
A complete global cap is never divided among panels without justification.
"""

import math

import numpy as np


CAPS = ('global_integer_l1_total', 'global_gershgorin_total', 'global_spectral_total_oracle',
        'integer_l1_per_panel', 'gershgorin_per_panel', 'maximum_panel_error_oracle', 'exact_panel_error_oracle')
TOTAL_CAP = (True, True, True, False, False, False, False)
BUDGETS = (.005, .01, .02, .05)
ORDERS = ('capture_order', 'best_certificate_oracle')


def energies(reference, candidates):
    if candidates.ndim != 3 or candidates.shape[1:] != reference.shape or min(reference.shape) < 1:
        raise ValueError('Matching nonempty output matrices required')
    e, y = [], []
    for first in range(0, reference.shape[1], 128):
        last = min(first + 128, reference.shape[1])
        e.append(np.square(candidates[:, :, first:last] - reference[:, first:last]).sum(axis=(1, 2)))
        y.append(np.square(reference[:, first:last]).sum())
    return np.stack(e, axis=-1), np.array(y)


def cap_values(error, residual_squared, gamma_integer, gamma_gersh, gamma_spectral):
    panels = error.shape[-1]
    total = residual_squared.sum(axis=-1)
    gi = total * float(gamma_integer); gg = total * gamma_gersh; gs = total * gamma_spectral
    values = [np.repeat(v[:, None], panels, axis=1) for v in (gi, gg, gs, gi, gg)]
    values += [np.repeat(error.max(axis=-1, keepdims=True), panels, axis=1), error]
    return np.stack(values, axis=1)


def certificates(error, reference, upper):
    modes, panels = error.shape
    if upper.shape != (modes, len(CAPS), panels) or reference.shape != (panels,):
        raise ValueError('Matching panel energies and caps required')
    assert np.isfinite(upper).all() and np.isfinite(error).all() and np.isfinite(reference).all()
    u = np.empty((modes, len(CAPS), 2, 4, panels + 1)); y = np.empty_like(u)
    orders = np.empty(u.shape[:-1] + (panels,), dtype=np.int16)
    accepted = np.empty(u.shape[:-1] + (2, panels + 1), dtype=bool)
    for mode in range(modes):
        for cap, total_cap in enumerate(TOTAL_CAP):
            assert np.all(upper[mode, cap] >= error[mode] * (1 - 1e-12))
            if total_cap:
                assert upper[mode, cap, 0] >= error[mode].sum() * (1 - 1e-12)
            for order in range(2):
                for b, tolerance in enumerate(BUDGETS):
                    gain = tolerance ** 2 * reference
                    if not total_cap:
                        gain = gain + upper[mode, cap] - error[mode]
                    permutation = (np.arange(panels) if order == 0 else
                        np.lexsort((np.arange(panels), -(reference > 0).astype(np.int8), -gain)))
                    key = (mode, cap, order, b); orders[key] = permutation
                    if total_cap:
                        u[key] = upper[mode, cap, 0]
                    else:
                        u[key] = upper[mode, cap].sum() - np.r_[0., np.cumsum((upper[mode, cap] - error[mode])[permutation])]
                    # All outputs observed: use their actual error, including
                    # the total-cap case. No such full paired pass is free.
                    u[key][-1] = error[mode].sum()
                    y[key] = np.r_[0., np.cumsum(reference[permutation])]
                    for denominator in range(2):
                        lower = y[key] if denominator == 0 else reference.sum()
                        accepted[key + (denominator,)] = (lower > 0) & (u[key] <= tolerance ** 2 * lower)
    return dict(cap_upper_by_prefix=u, reference_lower_by_prefix=y, orders=orders, accepted_by_prefix=accepted)


def resource_plan(shape, full_rows, *, common_panel_set=True):
    m, k, n = shape
    if min(shape) < 1 or full_rows is not None and (full_rows < m or full_rows % m):
        raise ValueError('Positive shape and complete preparation-owning groups required')
    scope = m if full_rows is None else full_rows
    if scope > m and not common_panel_set:
        raise ValueError('Full-call weight reuse requires a common queried panel set; per-group independent sets unpriced')
    p = math.ceil(n / 128); kh = math.ceil(k / 128); kl = math.ceil(k / 256)
    return dict(shape=list(shape), full_rows=full_rows, scope_rows=scope, groups=scope // m,
        panels=p, high_k=kh, low_k=kl, ratio=kl / kh, baseline_issues=m * kh * p,
        common_panel_set_per_invocation=common_panel_set,
        logical_weight_bf16_bytes=2 * k * n, valid_k_padded_weight_bytes=2 * k * 128 * p,
        high_reduction_padded=128 * kh, low_reduction_padded=256 * kl,
        programmed_padded_weight_bytes=2 * kh * 128 * 128 * p,
        low_programmed_padded_weight_bytes=2 * kl * 256 * 128 * p,
        full_scope_verified=full_rows is not None,
        programming_model='common N128 panels; complete K128/K256 coefficient loads in the declared BF16-view traffic model; one K-tile PE context')


def paid_costs(plan, accepted):
    m, k, n = plan['shape']; p, kh, kl, g = (plan[x] for x in ('panels', 'high_k', 'low_k', 'groups'))
    h = np.arange(1, p + 1)
    if accepted.shape[-1] != p:
        raise ValueError('Every nonempty panel prefix must be retained')
    general = 3 * plan['scope_rows'] * k + 3 * n * k + 4 * plan['scope_rows'] * n + 8 * plan['scope_rows'] * 128 * h + 64 * plan['scope_rows']
    k_high, k_low = plan['high_reduction_padded'], plan['low_reduction_padded']
    arguments = m * (2 * k_high + k_low) + 256 * k_low
    result = 2 * plan['scope_rows'] * 128 * 4
    capacity = (general <= 64 * 1024 ** 2) & (arguments <= 2 * 1024 ** 2) & (result <= 2 * 1024 ** 2)
    enabled = (plan['ratio'] + h / p < 1) & capacity
    low = accepted & enabled
    raw_issued = m * (h * (kh + kl) + (p - h) * np.where(accepted, kl, kh))
    issued = np.where(enabled, raw_issued, plan['baseline_issues'])
    high_weight = plan['programmed_padded_weight_bytes']
    low_weight = plan['low_programmed_padded_weight_bytes']
    lower = np.where(accepted, low_weight - high_weight + high_weight * h / p, low_weight * h / p) / g
    upper = np.zeros(accepted.shape) + low_weight / g if g > 1 else lower
    programming = np.stack((lower, upper), axis=-1) * enabled[..., None]
    valid_lower = np.broadcast_to(2 * k * 128 * h / g, accepted.shape)
    valid_upper = np.zeros(accepted.shape) + 2 * k * 128 * p / g if g > 1 else valid_lower
    valid_programming = np.stack((valid_lower, valid_upper), axis=-1) * enabled[..., None]
    # Conservative extra setup: do not credit fewer low-K completion tiles.
    sl = np.broadcast_to(kl * h / g, accepted.shape)
    su = np.zeros(accepted.shape) + kl * p / g if g > 1 else sl
    setups = np.stack((sl, su), axis=-1) * enabled[..., None]
    source = m * k * (3 * h + (p - h) * np.where(accepted, 1, 2))
    source = np.where(enabled, source, 2 * m * k * p)
    padding = m * (h * (2 * (k_high - k) + k_low - k) +
        (p - h) * np.where(accepted, k_low - k, 2 * (k_high - k)))
    padding = np.where(enabled, padding, 2 * m * p * (k_high - k))
    np.testing.assert_array_equal(source + padding, issued * 256)
    return dict(issue_cost=issued / plan['baseline_issues'], raw_issue_cost=raw_issued / plan['baseline_issues'],
        served_low=low, enabled=enabled, extra_pe_program_bytes=programming,
        valid_k_extra_pe_program_bytes=valid_programming, extra_tile_setups=setups,
        lhs_issue_bytes=issued * 256, fp32_return_bytes=issued * 512,
        general_to_argument_source_bytes=source, generated_argument_padding_bytes=padding,
        source_quantization_read_bytes=2 * m * k * enabled, candidate_write_bytes=m * k * enabled,
        source_norm_elements=2 * m * k * enabled,
        general_reservation_bytes=general, argument_reservation_bytes=arguments,
        result_reservation_bytes=result, capacity_legal=capacity)
