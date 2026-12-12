"""Exact opportunity bounds for a fixed adjacent-pair triangle/Cauchy class.

No receiving GEMM. Exact research arithmetic is not a cheap finite hardware
implementation; the stored Gram-formation enclosure has explicit IEEE premises.
"""

from fractions import Fraction as F
from math import isqrt


def dyadic(integer, exponent):
    return F(integer << exponent) if exponent >= 0 else F(integer, 1 << -exponent)


def bf16_value(word):
    if not 0 <= word < 65536 or (word >> 7) & 255 == 255:
        raise ValueError("A finite BF16 word is required")
    exponent, fraction = (word >> 7) & 255, word & 127
    coefficient = fraction + (128 if exponent else 0)
    return dyadic(-coefficient if word & 32768 else coefficient,
                  exponent - 134 if exponent else -133)


def residual(word, scale_exponent, qmax):
    if not -160 <= scale_exponent <= 128 or qmax not in (7, 31, 127):
        raise ValueError("A bounded declared symmetric quantizer is required")
    value = bf16_value(word)
    scale = dyadic(1, scale_exponent)
    scaled = value / scale
    magnitude, remainder = divmod(abs(scaled.numerator), scaled.denominator)
    twice = 2 * remainder
    magnitude += twice > scaled.denominator or (twice == scaled.denominator and magnitude % 2)
    code = -magnitude if value < 0 else magnitude
    if abs(code) > qmax:
        raise ValueError("The given containing scale cannot encode this value")
    return code * scale - value


def pair_energies(errors, gram_codes, weight_exponents):
    if len(errors) % 2 or len(gram_codes) * 2 != len(errors) or len(weight_exponents) != len(gram_codes):
        raise ValueError("Complete adjacent pairs and coefficient exponents are required")
    energies = []
    for j, ((a, b, c), exponent) in enumerate(zip(gram_codes, weight_exponents, strict=True)):
        if a < 0 or b < 0 or c * c > a * b:
            raise ValueError("PSD pair Grams are required")
        left, right = errors[2 * j:2 * j + 2]
        value = (a * left * left + b * right * right + 2 * c * left * right)
        energies.append(value * dyadic(1, 2 * exponent))
    return energies


def radical_sum_squared_bounds(energies, bits=64):
    """Dyadic enclosure of (sum sqrt(e))² with one common root step.

    The step is relative to the largest energy, not an absolute error cutoff.
    Reconstructible pair energies are hashed by callers instead of duplicated.
    """
    if not energies or any(x < 0 for x in energies) or not 1 <= bits <= 128:
        raise ValueError("Nonempty nonnegative dyadic energies and a bounded precision are required")
    if any(x.denominator & (x.denominator - 1) for x in energies):
        raise ValueError("Dyadic energies are required")
    maximum = max(energies)
    if maximum == 0:
        return F(0), F(0), 0
    log2 = maximum.numerator.bit_length() - maximum.denominator.bit_length()
    step_exponent = log2 // 2 - bits
    step_squared = dyadic(1, 2 * step_exponent)
    lower = upper = 0
    for energy in energies:
        scaled = energy / step_squared
        root = isqrt(scaled.numerator // scaled.denominator)
        lower += root
        upper += root + (root * root * scaled.denominator != scaled.numerator)
    return dyadic(lower * lower, 2 * step_exponent), dyadic(upper * upper, 2 * step_exponent), step_exponent


def formation_bound(recorded_gershgorin, trace, outputs, reduction, weight_exponents):
    """Conditional upper norm: standard IEEE binary64 dot and positive sum.

    gamma_2K bounds each Gram dot; N*trace bounds a row of absolute dot errors.
    A checked common dyadic lattice excludes nonzero subnormal intermediates.
    This does not assert arbitrary BLAS/device implementations meet the model.
    """
    if outputs < 1 or reduction < 1 or trace < 0 or recorded_gershgorin < 0 or not weight_exponents:
        raise ValueError("Positive dimensions and nonnegative norm data are required")
    smallest = min(weight_exponents)
    largest = max(weight_exponents)
    if (2 * smallest < -1022
            or reduction * outputs * 127 ** 2 * dyadic(1, 2 * largest) >= dyadic(1, 1022)):
        raise ValueError("The standard no-underflow/overflow formation premise is unavailable")
    unit = F(1, 1 << 53)
    if max(outputs, 2 * reduction) * unit >= F(1, 2):
        raise ValueError("The rounding bound is outside its domain")
    gamma_dot = 2 * reduction * unit / (1 - 2 * reduction * unit)
    gamma_sum = outputs * unit / (1 - outputs * unit)
    return recorded_gershgorin / (1 - gamma_sum) + outputs * gamma_dot * trace
