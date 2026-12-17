"""A shared sphere with independently bounded leading receiving coordinates."""

import numpy as np


def clipped_quadratics(coefficients, linear, intervals):
    lo, hi = intervals.T
    lower = coefficients * lo**2 + 2 * linear * lo
    upper = coefficients * hi**2 + 2 * linear * hi
    chosen = np.where(lower >= upper, lo, hi)
    concave = coefficients < 0
    divisor = np.where(concave, coefficients, -1.)
    interior = np.clip(-linear / divisor, lo, hi)
    chosen = np.where(concave, interior, chosen)
    return coefficients * chosen**2 + 2 * linear * chosen, chosen


def upper_risk(center, widths, observed, divisor, intervals):
    """Optimize a scalar dual for declared head intervals on a unit sphere."""
    factor = divisor**2 - 1
    diagonal = factor * widths**2
    linear = widths * (factor * center + observed)
    constant = factor * (center @ center) + 2 * (observed @ center) - 1
    length = len(intervals)
    head, tail = diagonal[:length], diagonal[length:]
    forcing, remaining = linear[:length], linear[length:]
    scale = max(float(diagonal.max()), float(np.linalg.norm(linear)), 1e-20)
    boundary = float(tail.max()) if len(tail) else 0.
    low, high = scale * 1e-15, max(scale * 1e-15, float(diagonal.max()) - boundary + np.linalg.norm(linear))
    best = float("inf")
    for _ in range(40):
        gap = (low + high) / 2
        multiplier = boundary + gap
        terms, x = clipped_quadratics((head - boundary) - gap, forcing, intervals)
        pole = (boundary - tail) + gap
        y = remaining / pole
        upper = constant + multiplier + terms.sum() + remaining @ y
        best = min(best, float(upper))
        if x @ x + y @ y > 1:
            low = gap
        else:
            high = gap
    return best
