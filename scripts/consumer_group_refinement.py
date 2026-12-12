"""Equal-cost group refinement for a frozen I - 1 p^T consumer objective.

This solves a restricted algebraic problem, not a finite neural error bound.
It extends the action granularity of the LAMP comparator, without claiming
a new general optimization principle or a native hardware implementation.
"""

from fractions import Fraction as F


def group_statistics(weights, width):
    values = tuple(F(value) for value in weights)
    if not isinstance(width, int) or isinstance(width, bool) or width < 2:
        raise ValueError("Groups must contain at least two components")
    if not values or len(values) % width or any(value < 0 for value in values) or sum(values) <= 0:
        raise ValueError("Nonnegative weights with positive total and complete groups are required")
    groups = [values[start:start + width] for start in range(0, len(values), width)]
    return tuple(map(sum, groups)), tuple(map(min, groups))


def residual(masses, minima, selected):
    remaining = [group for group in range(len(masses)) if group not in selected]
    if not remaining:
        return F(0)
    return 1 + (sum(masses[group] for group in remaining) - 2 * min(minima[group] for group in remaining)) / sum(masses)


def select_groups(weights, width, threshold):
    """Minimize the number of refined whole groups; every group has equal cost."""
    threshold = F(threshold)
    if threshold < 0:
        raise ValueError("A nonnegative threshold is required")
    masses, minima = group_statistics(weights, width)
    total = sum(masses)
    best = tuple(range(len(masses)))
    for anchor in range(len(masses)):
        allowance = (threshold - 1) * total + 2 * minima[anchor]
        used = masses[anchor]
        if used > allowance:
            continue
        remaining = {anchor}
        eligible = sorted((group for group in range(len(masses))
                           if group != anchor and minima[group] >= minima[anchor]),
                          key=lambda group: (masses[group], group))
        for group in eligible:
            if used + masses[group] > allowance:
                break
            used += masses[group]
            remaining.add(group)
        chosen = tuple(group for group in range(len(masses)) if group not in remaining)
        if (len(chosen), chosen) < (len(best), best):
            best = chosen
    return best


def mass_greedy(weights, width, threshold):
    masses, minima = group_statistics(weights, width)
    selected = []
    for group in sorted(range(len(masses)), key=lambda group: (-masses[group], group)):
        if residual(masses, minima, selected) <= F(threshold):
            break
        selected.append(group)
    return tuple(sorted(selected))


def component_greedy_closure(weights, width, threshold):
    """Sort scalar importance first, then close the resulting mask to groups."""
    group_statistics(weights, width)
    values = tuple(map(F, weights))
    total = sum(values)
    selected = set()
    for index in sorted(range(len(values)), key=lambda index: (-values[index], index)):
        remaining = [i for i in range(len(values)) if i not in selected]
        if not remaining:
            score = F(0)
        elif len(remaining) == 1:
            p = values[remaining[0]] / total
            score = max(p, 1 - p)
        else:
            score = 1 + (sum(values[i] for i in remaining) - 2 * min(values[i] for i in remaining)) / total
        if score <= F(threshold):
            break
        selected.add(index)
    return tuple(sorted({index // width for index in selected}))
