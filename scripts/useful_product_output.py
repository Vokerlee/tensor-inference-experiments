"""Exact source fit and ideal rational epilogue for output diagnostics only."""

from fractions import Fraction as F
from math import lcm


def aggregate_record(value):
    """Keep exact large rational sums without decimal integer string limits."""
    value = F(value)
    return dict(numerator_hex=hex(value.numerator), denominator_hex=hex(value.denominator))


def coefficients(source, current, previous=None):
    k = len(source)
    if not k or len(current) != k or (previous is not None and len(previous) != k):
        raise ValueError("equal nonempty vectors required")
    error = [q - x for x, q in zip(source, current, strict=True)]
    sq, se = sum(current), sum(error)
    qq = sum(v * v for v in current)
    eq = sum(a * b for a, b in zip(error, current, strict=True))
    qvar = F(qq) - F(sq * sq, k)
    covariance = F(eq) - F(se * sq, k)
    if previous is None:
        a = covariance / qvar if qvar else F()
        return a, (F(se) - a * sq) / k, F()
    sv = sum(previous)
    qv = sum(a * b for a, b in zip(current, previous, strict=True))
    ev = sum(a * b for a, b in zip(error, previous, strict=True))
    vv = sum(v * v for v in previous)
    cross = F(qv) - F(sq * sv, k)
    pivot = F(vv) - F(sv * sv, k)
    target = F(ev) - F(se * sv, k)
    if qvar:
        pivot -= cross * cross / qvar
        target -= covariance * cross / qvar
    if pivot < 0 or (not pivot and target):
        raise ValueError("invalid extra-key geometry")
    c = target / pivot if pivot else F()
    a = (covariance - c * cross) / qvar if qvar else F()
    b = (F(se) - a * sq - c * sv) / k
    return a, b, c


def dot_range(k, source_peak, weight_peak):
    if k <= 0 or source_peak < 0 or weight_peak < 0:
        raise ValueError("invalid dot domain")
    bound = k * source_peak * weight_peak
    if bound >= 1 << 62:
        raise ValueError("int64 absolute-dot safety bound exceeded")
    return bound


def output_sse(reference, current, constant, previous, fit):
    """Ideal exact cached products and rational correction; no FP32 claim."""
    a, b, c = map(F, fit)
    denominator = lcm(a.denominator, b.denominator, c.denominator)
    aa, bb, cc = [int(value * denominator) for value in (a, b, c)]
    total = 0
    for ref, now, one, old in zip(reference, current, constant, previous, strict=True):
        numerator = (int(now) - int(ref)) * denominator
        numerator -= aa * int(now) + bb * int(one) + cc * int(old)
        total += numerator * numerator
    return F(total, denominator * denominator)
