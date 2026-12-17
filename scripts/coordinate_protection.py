"""Choose protected output coordinates using numerical receiver contracts."""

from math import fsum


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
