"""Choose protected output coordinates using numerical receiver contracts."""

from fractions import Fraction
from math import fsum, sqrt


def deflation_order(covariance, count):
    """Choose positive-semidefinite principal deletions by a row-sum bound."""
    n = len(covariance)
    assert 0 <= count < n
    values = tuple(tuple(map(abs, row)) for row in covariance)
    active = list(range(n))
    mass = [sum(row) for row in values]
    result = []
    for _ in range(count):
        def bound(lane):
            return max(mass[i] - values[i][lane] for i in active if i != lane)

        chosen = min(active, key=lambda lane: (bound(lane), lane))
        active.remove(chosen)
        result.append(chosen)
        for i in active:
            mass[i] -= values[i][chosen]
    return tuple(result)


def credit(reference, error, divisor):
    """Per-coordinate contributions to the fixed-budget normalized chord test."""
    pressure = 4 * divisor**2 - 1
    return tuple(pressure * loss + 4 * value**2 for value, loss in zip(reference, error, strict=True))


def minimum_size(credits, threshold, order):
    """Return the size of the first adequate prefix of an ordered protection set."""
    if threshold <= 0:
        return 0
    total = 0
    for used, lane in enumerate(order, 1):
        total += credits[lane]
        if total >= threshold:
            return used
    return None


def chord(reference, error, protected, epsilon):
    selected = set(protected)
    anchor = fsum(reference[lane]**2 for lane in selected) + epsilon
    debt = fsum(loss for lane, loss in enumerate(error) if lane not in selected)
    return debt / (anchor + debt / 4)


def ratio_choice(squares, errors, epsilon, width):
    """Minimize the shared-coordinate chord bound at fixed cardinality."""
    from heapq import nlargest

    energy = sum(errors)
    ratio = energy / epsilon
    while True:
        picked = tuple(nlargest(width, range(len(squares)),
                                key=lambda lane: (errors[lane] + ratio * squares[lane], -lane)))
        anchor = epsilon + sum(squares[lane] for lane in picked)
        debt = max(0, energy - sum(errors[lane] for lane in picked))
        updated = debt / anchor
        if updated >= ratio:
            return picked, debt / (anchor + debt / 4)
        ratio = updated


def allocate(curves, budget):
    """Minimize total loss by allocating integer coordinate counts to sites."""
    costs = [0] + [None] * budget
    history = []
    for curve in curves:
        next_costs = [None] * (budget + 1)
        chosen = [None] * (budget + 1)
        for previous, value in enumerate(costs):
            if value is None:
                continue
            for width, loss in enumerate(curve[:budget - previous + 1]):
                total = previous + width
                objective = value + loss
                if next_costs[total] is None or objective < next_costs[total]:
                    next_costs[total] = objective
                    chosen[total] = width
        costs = next_costs
        history.append(chosen)
    result = []
    best = costs[budget]
    for choices in reversed(history):
        result.append(choices[budget])
        budget -= result[-1]
    assert budget == 0
    return tuple(reversed(result)), best


def signed_receiver_budget(gramian, divisor, side, reach=Fraction(1)):
    """Maximum constant tail error for y0 + t*y1 on one signed interval."""
    assert side in (-1, 1) and 0 < reach <= 1
    a, b, c = gramian
    linear = side * b
    low = 1 / Fraction(reach)
    inverse = max(low, Fraction(-linear, 2 * c)) if c else low
    return (a + linear * inverse + c * inverse**2) / divisor**2


def signed_reach(gramian, divisor, side, error, bins):
    """Largest dyadic interval ending at zero within the error budget."""
    low, high = 0, bins + 1
    while low + 1 < high:
        middle = (low + high) // 2
        if error <= signed_receiver_budget(gramian, divisor, side, Fraction(middle, bins)):
            low = middle
        else:
            high = middle
    return low


def conditioned_chord(anchor, candidate_tail, error):
    """Sharp augmented chord given the repaired candidate and a tail error ball."""
    if error == 0:
        return 0.0
    full = anchor + candidate_tail
    if error <= candidate_tail:
        return 2 * error / (full + sqrt(full * (full - error)))
    dot = full - sqrt(candidate_tail * error)
    length = sqrt(full * (anchor + (sqrt(candidate_tail) - sqrt(error))**2))
    if dot >= 0:
        return 2 * anchor * error / (length * (length + dot))
    return 2 * (1 - dot / length)
