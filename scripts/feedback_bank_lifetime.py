"""Finite transcript budgets, not a new general robust-sketching theorem."""

import math

import numpy as np

from native_scalar_gate import ScalarModel, constant
from fractions import Fraction


def query_vertices(invocations, groups, budget):
    if any(type(x) is not int for x in (invocations, groups, budget)):
        raise ValueError('Integer lifetime, cohort size and rejection budget required')
    if min(invocations, groups) < 1 or not 0 <= budget <= invocations * groups:
        raise ValueError('Invalid lifetime or rejection budget')
    return groups * sum(sum(math.comb(groups * t, k) for k in range(min(budget - 1, groups * t) + 1))
                        for t in range(invocations)) if budget else 0


def explicit_targets(invocations, groups, budget):
    """Offline exhaustive target tree; current-cohort targets ignore its prefix."""
    query_vertices(invocations, groups, budget)
    targets = set()

    def visit(call, group, prior, current, rejected):
        if call == invocations or rejected == budget:
            return
        targets.add((call, group, prior))
        for mode in (0, 1):
            prefix = current + (mode,)
            if group + 1 == groups:
                visit(call + 1, 0, prior + prefix, (), rejected + mode)
            else:
                visit(call, group + 1, prior, prefix, rejected + mode)

    visit(0, 0, (), (), 0)
    return targets


def finite_traces(budget, *, hidden_seed=False):
    """Eight exact seeds; three safe bit reveals then a matching unsafe target.

    This is an abstract finite controller, not an actual neural/sketch kernel.
    Hidden-seed mode deliberately violates binary-feedback-only state evolution.
    """
    rows = []
    for seed in range(8):
        history, modes = [], []
        rejected = queries = wrong = forced = 0
        horizon = 2 if hidden_seed else 4
        for t in range(horizon):
            if rejected >= budget:
                modes.append('forced_HIGH')
                forced += 1
                continue
            queries += 1
            if t + 1 < horizon:
                mode = 0 if hidden_seed else (seed >> (2 - t)) & 1
            else:
                target = seed if hidden_seed else sum(bit << (2 - i) for i, bit in enumerate(history))
                mode = int(target != seed)
                wrong += int(mode == 0)
            modes.append('HIGH' if mode else 'LOW')
            history.append(mode)
            rejected += mode
        rows.append(dict(seed=seed, modes=modes, queries=queries, forced_high=forced,
                         high=sum(mode != 'LOW' for mode in modes), low=modes.count('LOW'), inaccurate_low=wrong))
    return rows


def from_norm(upper, observation_radius, kernel_radius, low_norm, table, tolerance):
    model = ScalarModel()
    if not table['enabled'] or low_norm <= 0:
        return False, np.float32(math.inf), np.float32(0)
    added = model.operation('add', upper, observation_radius)
    squared = model.operation('mul', added, added)
    statistical = model.operation('sqrt', model.operation('div', squared, table['lower_sum']))
    lhs = model.operation('add', statistical, kernel_radius)
    eps = Fraction(tolerance)
    rhs = model.operation('mul', constant(eps / (1 + eps), False), low_norm, upward=False)
    return bool(lhs <= rhs and rhs > 0), lhs, rhs
