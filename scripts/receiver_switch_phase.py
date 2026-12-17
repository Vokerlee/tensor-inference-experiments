"""Find when deployment switching costs change the signed receiver graph."""

from fractions import Fraction
from itertools import product

from binary_receiver_cut import gauge, interaction


def phase(count, pairs, norm, switch):
    """Split the error-price axis at sign changes and check each open interval."""
    if not pairs:
        return dict(open=[True], boundaries=[], at_boundaries=[], at_zero=True)
    threshold = 2 * switch * norm
    coefficients = tuple((i, j, interaction(values)) for i, j, values in pairs)
    roots = sorted({Fraction(threshold, d) for _, _, d in coefficients if threshold and d > 0})

    def regular(price):
        signed = tuple((i, j, (price * d - threshold)) for i, j, d in coefficients)
        edges = [(i, j, (0, 0, 0, value)) for i, j, value in signed]
        labels, _ = gauge(count, edges)
        # Separate exhaustive check of common relabeling on the small replay graph.
        exhaustive = any(all(value * (1 if state[i] == state[j] else -1) <= 0
                             for i, j, value in signed) for state in product(range(2), repeat=count))
        assert (labels is not None) == exhaustive
        return labels is not None

    endpoints = [Fraction(0), *roots]
    samples = [(a + b) / 2 for a, b in zip(endpoints, endpoints[1:])]
    samples.append(endpoints[-1] + 1)
    return dict(open=[regular(p) for p in samples], boundaries=[float(r) for r in roots],
                at_boundaries=[regular(r) for r in roots], at_zero=regular(0))


def phase_control():
    # An even cycle moves from all-negative to one positive edge to
    # two positive edges. A larger multiplier can restore cut structure.
    low = (0, 0, 0, 2)
    high = (0, 0, 0, 4)
    flat = (0, 0, 0, 0)
    pairs = ((0, 1, high), (1, 2, low), (2, 3, flat), (0, 3, flat))
    result = phase(4, pairs, norm=2, switch=1)
    assert result == dict(open=[True, False, True], boundaries=[1.0, 2.0],
                          at_boundaries=[True, True], at_zero=True)
    return result
