"""Numerical joint dual for box, group sums and output-space relative risk."""

import numpy as np


def evaluate(multiplier, diagonal, linear, factor, constant, low, high, starts, sizes):
    """Evaluate the dual for one positive diagonal, preserving group sums."""
    weight = 1 / (multiplier + diagonal)
    inverse_rows = weight[:, None] * factor.T
    mass = np.add.reduceat(weight, starts)
    row_sum = np.add.reduceat(inverse_rows, starts, axis=0)
    centered_rows = inverse_rows - weight[:, None] * np.repeat(row_sum / mass[:, None], sizes, axis=0)
    small = np.eye(len(factor)) - factor @ centered_rows
    try:
        triangular = np.linalg.cholesky((small+small.T) / 2)
    except np.linalg.LinAlgError:
        return None
    objective = linear + diagonal * (low + high) / 2
    rhs = weight * objective
    centered_rhs = rhs - weight * np.repeat(np.add.reduceat(rhs, starts)/mass, sizes)
    image = factor @ centered_rhs
    correction = np.linalg.solve(triangular.T, np.linalg.solve(triangular, image))
    candidate = centered_rhs + centered_rows @ correction
    total = constant + multiplier - diagonal @ (low*high) + objective @ candidate
    return float(total), candidate


def price_diagonal(diagonal, linear, factor, constant, low, high, sizes, ceiling):
    """Optimize the single shared energy multiplier for fixed lane prices."""
    starts = np.cumsum((0, *sizes[:-1]))
    objective = linear + diagonal * (low + high)/2
    edge = ceiling + float(np.linalg.norm(objective)) + max(ceiling, 1e-12)*1e-10
    lower, upper = max(ceiling, 1e-12)*1e-13, max(edge, 1e-12)
    best = evaluate(upper, diagonal, linear, factor, constant, low, high, starts, sizes)
    assert best is not None
    for _ in range(25):
        trial = (lower + upper) / 2
        outcome = evaluate(trial, diagonal, linear, factor, constant, low, high, starts, sizes)
        if outcome is None:
            lower = trial
            continue
        value, candidate = outcome
        if value < best[0]:
            best = outcome
        if candidate @ candidate > 1:
            lower = trial
        else:
            upper = trial
    return best


def solve(factor, linear, constant, low, high, sizes, ceiling, rounds=5):
    """Propose lane-box prices, retaining only upper scores from valid trials."""
    prices = np.zeros(len(linear))
    best, optimizer = price_diagonal(prices, linear, factor, constant, low, high, sizes, ceiling)
    accepted = 0
    for _ in range(rounds):
        derivative = (optimizer-low)*(optimizer-high)
        active = (prices > 0) | (derivative > 0)
        if not np.any(active):
            break
        maximum = float(np.max(np.abs(derivative[active])))
        if not maximum:
            break
        for rate in (.25, .0625, .015625):
            proposal = np.maximum(0., prices + max(ceiling, 1e-12)*rate*derivative/maximum)
            upper, trial = price_diagonal(proposal, linear, factor, constant, low, high, sizes, ceiling)
            if upper < best:
                prices, best, optimizer = proposal, upper, trial
                accepted += 1
                break
        else:
            break
    return best, int(np.count_nonzero(prices)), accepted
