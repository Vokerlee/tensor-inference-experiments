"""Necessary opportunity bound, NOT an implemented sampler or certificate.

Fixed useful RNE trace; observer sees two leading discarded bits and samples
one of at most eight subsequent bits. Independent observer coins only. Using
7 < log(2000) deliberately understates the Hoeffding radius at alpha=1e-3.
No random draws, new products or rounding trajectories are required.
"""

from fractions import Fraction as F


def information_floor(flags, units):
    flags, units = list(flags), list(units)
    if len(flags) != len(units):
        raise ValueError("Every flag needs its rounding-unit exponent")
    count, variance, bias = 0, F(0), F(0)
    for flag, exponent in zip(flags, units, strict=True):
        flag, exponent = int(flag), int(exponent)
        if not 0 <= flag < 128 or not -32768 <= exponent <= 127:
            raise ValueError("Invalid saved observation")
        if flag & 1:
            if flag & 64 or exponent == -32768:
                raise ValueError("Zero exact inputs cannot have a discarded tail")
            coefficient = F(2) ** (exponent - 2)
            count += 1
            variance += coefficient * coefficient
            bias += coefficient / 256
    return count, variance, bias


def possible(candidate, allowance, variance, bias, epsilon):
    candidate, allowance, variance, bias, epsilon = map(
        F, (candidate, allowance, variance, bias, epsilon))
    if min(allowance, variance, bias) < 0 or epsilon <= 0:
        raise ValueError("Allowances must be nonnegative and budget positive")
    if not candidate:
        return False
    remaining = epsilon * abs(candidate) / (1 + epsilon) - allowance - bias
    return remaining >= 0 and remaining * remaining >= F(7, 2) * variance
