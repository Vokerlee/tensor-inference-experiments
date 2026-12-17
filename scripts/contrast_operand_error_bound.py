"""Pre-issue absolute error bounds shared by contrast lowering choices."""

from itertools import product

from contrast_operand_lowering import (
    MODES, arithmetic, exact, quantize, round_binary, term_plan,
)


def signed_support(values, coefficients):
    lo, hi = min(values), max(values)
    positive = sum(max(0, coeff) for coeff in coefficients)
    negative = sum(min(0, coeff) for coeff in coefficients)
    return lo * positive + hi * negative, hi * positive + lo * negative


def radius(values, coefficients):
    return min(max(map(abs, values)) * sum(map(abs, coefficients)),
               sum(map(abs, values)) * max(map(abs, coefficients)))


def partial_support(source, fixed, source_error, weight_error):
    a, b = signed_support(source_error, fixed)
    c, d = signed_support(source, weight_error)
    symmetric = radius(source_error, fixed) + radius(source, weight_error)
    return a + c, b + d, symmetric


def bound(terms, width, source_bits, weight_bits, unit, source_unit=None, observer_group=None, prospective=False):
    """Bound signed decoded error and a conservative ordered FP32 allowance."""
    lower = upper = absolute = magnitude = issue = updates = 0
    output_low = output_high = 0
    observer_group = width if observer_group is None else observer_group
    assert observer_group > 0
    for term in terms:
        for start in range(0, len(term.source), width):
            left = term.source[start:start + width]
            fixed = term.filter[start:start + width]
            source = left if source_unit is None else tuple(
                round_binary(value, source_unit, 8, -133) for value in left)
            source = source if source_bits is None else quantize(source, source_bits)
            weights = fixed if weight_bits is None else quantize(fixed, weight_bits)
            source_error = tuple(a - b for a, b in zip(source, left, strict=True))
            weight_error = tuple(a - b for a, b in zip(weights, fixed, strict=True))
            for first in range(0, len(left), observer_group):
                group = slice(first, first + observer_group)
                a, b, delta = partial_support(source[group], fixed[group], source_error[group], weight_error[group])
                added = (term.coefficient * a, term.coefficient * b)
                lower += min(added)
                upper += max(added)
                absolute += abs(term.coefficient) * delta
                if prospective:
                    out_lo, out_hi = signed_support(source[group], weights[group])
                    limits = (term.coefficient * out_lo, term.coefficient * out_hi)
                    output_low += min(limits)
                    output_high += max(limits)
                updates += 1
            magnitude += abs(term.coefficient) * radius(source, weights)
            issue += 1
    # Every partial dot and accumulation error is propagated by at
    # most this many FP32 roundings. Scaling at the epilogue uses
    # small integral coefficients, and its magnitude is charged here.
    depth = 2 * issue + len(terms) + 1
    assert depth < 1 << 20
    assert magnitude == 0 or magnitude.bit_length() + unit <= 126
    normal = -(-(2 * depth * magnitude) // (1 << 24))
    coefficient = max(abs(term.coefficient) for term in terms)
    subnormal = 2 * depth * coefficient * (1 << max(0, -149 - unit))
    result = dict(lower=lower, upper=upper, absolute=absolute, roundoff=normal + subnormal)
    if observer_group != width:
        result["updates"] = updates
    if prospective:
        result["output"] = (output_low - result["roundoff"], output_high + result["roundoff"])
    return result


def verify(terms, budget, result):
    raw = exact(terms)
    error = result["exact"] - raw
    assert budget["lower"] <= error <= budget["upper"]
    assert abs(error) <= budget["absolute"]
    assert abs(result["fp32"] - result["exact"]) <= budget["roundoff"]
    return error


def controls():
    checked = 0
    for seed, mode, bits, width in product(range(9), MODES, (4, 8), (2, 4)):
        frames = tuple(tuple((seed * (t + 1) + i * (17 - 2 * t)) % 61 - 30
                             for i in range(4)) for t in range(4))
        filters = tuple(tuple((seed * (i + 1) - t * (7 + i)) % 49 - 24
                              for i in range(4)) for t in range(3))
        terms = term_plan(mode, frames, filters)
        actual = arithmetic(terms, width, bits, 8, -5)
        budget = bound(terms, width, bits, 8, -5)
        verify(terms, budget, actual)
        checked += 1
    return checked
