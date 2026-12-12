"""Exact model of an RNE sum and information in its discarded fraction bits.

This bounds rounding of the SAME supplied terms, not operand quantization.
Exact interval accumulation is an optimistic information screen, not a cheap
implemented monitor. Exponent range and physical circuitry require validation.
"""

from fractions import Fraction as F


def power(exponent):
    return F(2) ** exponent


def rounded_step(value, precision):
    value = F(value)
    if not isinstance(precision, int) or not 2 <= precision <= 24:
        raise ValueError("Two to twenty-four significant bits are required")
    if not value:
        return F(0), dict(unit=-32768, flags=64, tail8=0, sticky8=0, fraction=F(0), up=0, sign=1)
    magnitude = abs(value)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if magnitude < power(exponent):
        exponent -= 1
    unit = exponent - precision + 1
    scaled = magnitude / power(unit)
    integer = scaled.numerator // scaled.denominator
    fraction = scaled - integer
    up = int(fraction > F(1, 2) or (fraction == F(1, 2) and integer % 2))
    sign = -1 if value < 0 else 1
    quarter = fraction * 4
    prefix2 = quarter.numerator // quarter.denominator
    grs = prefix2 * 2 + int(quarter != prefix2)
    scaled8 = fraction * 256
    tail8 = scaled8.numerator // scaled8.denominator
    observation = dict(unit=unit, flags=grs | (up << 4) | ((sign < 0) << 5),
                       tail8=tail8, sticky8=int(scaled8 != tail8), fraction=fraction, up=up, sign=sign)
    return sign * power(unit) * (integer + up), observation


def defect_interval(observation, bits):
    if bits not in (0, 2, 4, 8):
        raise ValueError("The declared observation widths are 0, 2, 4 and 8")
    tail = observation["tail8"]
    sticky = observation["sticky8"]
    if observation["flags"] & 64 or (tail == 0 and not sticky):
        return F(0), F(0)
    scale = 1 << bits
    index = tail >> (8 - bits)
    discarded = bool(tail & ((1 << (8 - bits)) - 1)) or bool(sticky)
    lower = F(index, scale)
    upper = F(index + 1, scale) if discarded else lower
    up = (observation["flags"] >> 4) & 1
    if up:
        lower = max(lower, F(1, 2))
    else:
        upper = min(upper, F(1, 2))
    unit = (-1 if observation["flags"] & 32 else 1) * power(observation["unit"])
    ends = [unit * (up - endpoint) for endpoint in (lower, upper)]
    return min(ends), max(ends)


def trace(terms, precision, initial=0):
    current = F(initial)
    states, observations = [current], []
    intervals = {bits: [F(0), F(0)] for bits in (0, 2, 4, 8)}
    half_ulp = F(0)
    for term in terms:
        value = current + F(term)
        rounded, observation = rounded_step(value, precision)
        defect = rounded - value
        for bits, interval in intervals.items():
            lower, upper = defect_interval(observation, bits)
            assert lower <= defect <= upper
            interval[0] += lower
            interval[1] += upper
        if observation["fraction"]:
            half_ulp += power(observation["unit"]) / 2
        current = rounded
        states.append(current)
        observations.append(observation)
    return states, observations, intervals, half_ulp


def certifies(candidate, radius, epsilon):
    candidate, radius, epsilon = map(F, (candidate, radius, epsilon))
    if radius < 0 or epsilon <= 0:
        raise ValueError("A nonnegative radius and positive relative budget are required")
    lower_reference = abs(candidate) - radius
    return lower_reference > 0 and radius <= epsilon * lower_reference
