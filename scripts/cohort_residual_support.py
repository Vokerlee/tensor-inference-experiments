"""Common support for two rows with separate residual-energy budgets."""

from itertools import combinations

import numpy as np


def largest(scores, budget):
    """Top support with lane order as the tie-break."""
    return np.sort(np.argsort(-scores, kind='stable')[:budget])


def compromise(scores, budget, steps=12):
    """Bracket the discrete worst-row objective by weighted top supports."""
    totals = scores.sum(axis=1)
    lower, upper = 0., 1.
    dual = 0.
    candidate = None
    best = float('inf')
    seen = set()
    for index in range(steps+2):
        price = float(index) if index < 2 else (lower + upper) / 2
        support = largest(price*scores[0]+(1-price)*scores[1], budget)
        seen.add(tuple(support))
        tails = np.maximum(0., totals-scores[:, support].sum(axis=1))
        dual = max(dual, price*tails[0]+(1-price)*tails[1])
        objective = float(max(tails))
        if objective < best:
            best, candidate = objective, support
        if index >= 2:
            if tails[0] > tails[1]:
                lower = price
            else:
                upper = price
    return candidate, float(dual), best, len(seen)


def repair_break_even(terms, lanes, selected, outputs, weight_bytes):
    """First batch size with a byte saving over K256 8-bit source."""
    saved = terms//2 - lanes - 2*lanes//256
    overhead = lanes*outputs*weight_bytes + 2*selected
    return None if saved <= 0 else overhead//saved + 1


def controls():
    tested = 0
    for first in range(1, 6):
        for last in range(1, 6):
            scores = np.asarray(((first, 1, 0, 0), (0, 0, 2, last)), dtype=float)
            for budget in (1, 2, 3):
                support, lower, upper, _ = compromise(scores, budget)
                optimum = min(max(scores.sum(axis=1)-scores[:, indices].sum(axis=1))
                              for indices in combinations(range(4), budget))
                assert lower <= optimum + 1e-10 <= upper + 2e-10
                assert len(support) == budget
                tested += 1
    assert repair_break_even(256, 256, 256, 128, 1) is None
    assert repair_break_even(1024, 256, 256, 1, 1) == 4
    return tested+2
