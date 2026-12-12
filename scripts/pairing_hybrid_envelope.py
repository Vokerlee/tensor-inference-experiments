"""Exact opportunity ceilings when deterministic RNE is also an available action.

These are bounds for a free input-aware selector, not achievable error gains
or hardware policies. A mode and matching must be selected before its coins.
"""

from fractions import Fraction as F


EPSILON = F(1, 2**20)


def reference_lower(observed_squared, radius_squared, epsilon=EPSILON):
    a, r = F(observed_squared), F(radius_squared)
    epsilon = F(epsilon)
    if a < 0 or r < 0 or not 0 < epsilon < 1:
        raise ValueError('Nonnegative squared quantities and epsilon in (0,1) required')
    return max(F(), (1 - epsilon) * a - (1 / epsilon - 1) * r)


def envelope(pair_floors, rne_lowers, rne_uppers):
    if not pair_floors or not len(pair_floors) == len(rne_lowers) == len(rne_uppers):
        raise ValueError('Matching nonempty source collections required')
    values = [(F(l), F(d), F(u)) for l, d, u in zip(pair_floors, rne_lowers, rne_uppers, strict=True)]
    if any(l < 0 or d < 0 or u < d for l, d, u in values):
        raise ValueError('Nonnegative floors and ordered reference intervals required')
    pair_floor = sum((l for l, _, _ in values), F())
    rne_lower = sum((d for _, d, _ in values), F())
    rne_upper = sum((u for _, _, u in values), F())
    hybrid_floor = sum((min(l, d) for l, d, _ in values), F())
    absolute_cap = sum((max(F(), u - l) for l, _, u in values), F())
    if rne_upper:
        mandatory_cap = max(F(), 1 - pair_floor / rne_upper)
        floor_cap = 1 - hybrid_floor / rne_upper
        gain_cap = absolute_cap / rne_lower if rne_lower else F(1)
        hybrid_cap = min(F(1), floor_cap, gain_cap)
    else:
        mandatory_cap = hybrid_cap = F()
    return dict(rows=len(values), mandatory_pair_floor=str(pair_floor),
                rne_lower=str(rne_lower), rne_upper=str(rne_upper),
                mandatory_pair_aggregate_excluded=pair_floor > rne_upper,
                mandatory_pair_relative_gain_cap=str(mandatory_cap),
                hybrid_error_floor=str(hybrid_floor), hybrid_absolute_gain_cap=str(absolute_cap),
                hybrid_relative_gain_cap=str(hybrid_cap),
                hybrid_relative_gain_cap_decimal=float(hybrid_cap))
