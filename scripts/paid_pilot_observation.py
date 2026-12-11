"""Paid row-pilot acquisition for a fixed, complete paired observation gate.

The pilot only decides whether to buy the remaining observation. It never
accepts a candidate, changes its definition, or selects a new projection bank.
Costs are issue/byte demands under explicit schedules, not device energy.
"""

import math

import numpy as np


PILOT_ROWS = (1, 2, 4, 8)
AGGRESSIVENESS = (.25, .5, 1., 2., 4.)
BUDGETS = (.005, .01, .02, .05)
PROBES = 63


def decisions(error, reference, error_radius, reference_radius, lower, upper,
              tolerance, pilot_rows, aggressiveness):
    """Return full gate A, acquisition B, and final served-low event A & B."""
    if (error.ndim != 3 or reference.shape != error.shape or
            error.shape[-1] != PROBES or not 1 <= pilot_rows <= error.shape[1] or
            min(lower, upper, tolerance, aggressiveness) <= 0 or
            not np.isfinite(error).all() or not np.isfinite(reference).all()):
        raise ValueError("Finite matching bank/row/63 matrices and positive gate parameters required")
    te = np.square(error.astype(float)).sum(axis=(1, 2))
    ty = np.square(reference.astype(float)).sum(axis=(1, 2))
    en, yn = np.sqrt(te), np.sqrt(ty)
    full = ((yn > reference_radius) &
            ((en + error_radius) * math.sqrt(upper) <=
             tolerance * (yn - reference_radius) * math.sqrt(lower)))
    ep = np.square(error[:, :pilot_rows].astype(float)).sum(axis=(1, 2))
    yp = np.square(reference[:, :pilot_rows].astype(float)).sum(axis=(1, 2))
    acquire = (yp > 0) & (ep <= aggressiveness * tolerance ** 2 * lower / upper * yp)
    return full, acquire, full & acquire


def layout(shape, full_rows, planes=2):
    """Capacity witness for K-tile-outer, group-inner observation passes.

    This is a buffer/loop witness. SRAM bank ports and PE programming latency
    remain unspecified. No claim of cycle-accurate or energy feasibility follows.
    """
    m, k, n = shape
    if min(m, k, n) < 1 or full_rows is not None and (full_rows < m or full_rows % m):
        raise ValueError("Positive dimensions and complete equal-size groups required")
    scope = m if full_rows is None else full_rows
    groups = scope // m
    slots = planes * PROBES
    if slots > 128:
        raise ValueError("The complete prepared bank must fit one N128 output panel")
    bank = 2 * slots * k
    high_args = bank + 5 * m * k
    low_args = bank + 3 * m * k + 2 * 128 * k
    result_observer = 2 * scope * slots * 4
    # Retain source/D/Q, original W8 plus a complete BF16 view, final output,
    # prepared bank copy, and worst-case unreduced observation partials.
    metadata = groups * 64 + PROBES * n
    general = 5 * scope * k + 3 * n * k + 4 * scope * n + bank + result_observer + metadata
    capacities = dict(argument=2 * 1024 ** 2, result=2 * 1024 ** 2, general=64 * 1024 ** 2)
    legal = max(high_args, low_args) <= capacities['argument'] and result_observer <= capacities['result'] and general <= capacities['general']
    return dict(shape=list(shape), full_rows=full_rows, scope_rows=scope, groups=groups,
                full_scope_verified=full_rows is not None, planes=planes, slots=slots,
                prepared_bank_bytes=bank, high_arguments_bytes=high_args,
                low_arguments_bytes=low_args, result_observer_bytes=result_observer,
                general_reservation_bytes=general, capacities=capacities,
                capacity_legal=legal, k_high=math.ceil(k / 128),
                k_low=math.ceil(k / 256), n_panels=math.ceil(n / 128),
                baseline_issues=m * math.ceil(k / 128) * math.ceil(n / 128),
                main_weight_program_bytes=2 * n * k,
                loop_order=['prepare full fixed bank', 'all group pilot rows, K tile outer',
                            'all continuing group remaining rows, K tile outer',
                            'main high rows and main low rows, separate format passes if required'],
                other_groups_observed=False,
                programming_specialization='weight-stationary, one K-tile context; RHS rate unspecified')


def costs(plan, acquire, served_low, pilot_rows):
    """Per-saved-group contribution; other groups are bounded, never cloned.

    Extra PE bytes are relative to one full-call high-weight pass. Preparation
    owns one extra full W pass. A mixed high/low call may own one additional
    main pass; the PE format policy is not assumed to be free. Batched unknown
    groups cause interval-valued extra V/programming and setup demand.
    """
    m, k, _ = plan['shape']
    g, p, kh, kl = plan['groups'], plan['n_panels'], plan['k_high'], plan['k_low']
    prep = PROBES / plan['scope_rows']
    minimum = prep + 2 / p + kl / kh
    enabled = minimum < 1 and plan['capacity_legal']
    b = np.asarray(acquire, dtype=bool) if enabled else np.zeros_like(acquire, dtype=bool)
    low = np.asarray(served_low, dtype=bool) & b
    fraction = pilot_rows / m + (1 - pilot_rows / m) * b
    fraction = fraction if enabled else np.zeros_like(fraction)
    observed_rows = m * fraction
    observer_issues = 2 * kh * observed_rows
    main_issues = m * p * np.where(low, kl, kh)
    prep_issues = PROBES * kh * p / g if enabled else 0.
    issue_cost = (observer_issues + main_issues + prep_issues) / plan['baseline_issues']
    bank, w = plan['prepared_bank_bytes'], plan['main_weight_program_bytes']
    # Bound other groups' continuation and main-format mixing. These are
    # marginal contribution intervals, not a measured whole-call histogram.
    extra_main_upper = w / g if g > 1 else 0.
    local_lower = w / g + bank * (1 + b)
    local_upper = local_lower + extra_main_upper
    batch_lower = (w + bank * (1 + b)) / g
    batch_upper = (w + bank * (2 if g > 1 else 1 + b)) / g + extra_main_upper + np.zeros_like(b, dtype=float)
    programming = np.stack((np.stack((local_lower, local_upper), axis=-1),
                            np.stack((batch_lower, batch_upper), axis=-1)), axis=-2).astype(float)
    # Conservative extra tile setups: preparation and possible second main
    # format pass are also paid. Do not credit fewer low-K setups as a saving.
    prep_setups = kh * p / g
    main_extra_setups = kh * p / g if g > 1 else 0.
    local_setups = kh * (1 + b) + prep_setups
    batch_setups_low = kh * (1 + b) / g + prep_setups
    batch_setups_high = kh * (2 if g > 1 else 1 + b) / g + prep_setups + main_extra_setups + np.zeros_like(b, dtype=float)
    setups = np.stack((np.stack((local_setups, local_setups + main_extra_setups), axis=-1),
                       np.stack((batch_setups_low, batch_setups_high), axis=-1)), axis=-2)
    if not enabled:
        programming.fill(0); setups.fill(0)
    lhs_bytes = observer_issues * 256
    fp32_returns = (observer_issues + main_issues + prep_issues) * 512
    return dict(issue_cost=issue_cost, served_low=low, acquire=b,
                observer_lhs_bytes=lhs_bytes, observer_rows=observed_rows,
                fp32_return_bytes=fp32_returns,
                quantization_elements=k * observed_rows,
                extra_pe_program_bytes=programming, extra_tile_setups=setups,
                enabled=enabled, perfect_acceptance_issue_price=minimum,
                baseline_lhs_bytes=plan['baseline_issues'] * 256,
                preparation_lhs_bytes=prep_issues * 256,
                general_to_argument_source_bytes=6 * k * observed_rows + m * k * np.where(low, 1, 2),
                general_candidate_write_bytes=3 * k * observed_rows,
                general_to_argument_bank_bytes=bank / g if enabled else 0.,
                general_to_argument_extra_weight_bytes=np.array([k * plan['shape'][2] / g,
                    (2 if g > 1 else 1) * k * plan['shape'][2] / g]) if enabled else np.zeros(2),
                source_statistic_groups=math.ceil(k / 256) * observed_rows,
                norm_square_elements=2 * PROBES * observed_rows,
                coefficient_metadata_elements=plan['planes'] * PROBES * k / g if enabled else 0.)
