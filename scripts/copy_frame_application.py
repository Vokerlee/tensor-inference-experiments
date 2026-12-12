"""Exact replay of fixed diagnostic constants and archived source SSE values."""

from fractions import Fraction
import math


def rational(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("A finite nonnegative stored diagnostic value is required")
    return Fraction.from_float(value)


def source_comparison(low_groups, high_groups, lower, upper):
    low = sum(map(rational, low_groups), Fraction())
    high = sum(map(rational, high_groups), Fraction())
    margin = rational(lower) * low - rational(upper) * high
    return dict(low=[low.numerator, low.denominator],
                high=[high.numerator, high.denominator],
                margin=[margin.numerator, margin.denominator],
                excluded=margin > 0)
