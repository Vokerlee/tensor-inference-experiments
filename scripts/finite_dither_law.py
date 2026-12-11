"""Exact digital subtractive-dither convention for a prepared observer.

Classical dither and randomized-norm principles are prior art. These helpers
specify a finite lattice, half-up ties and explicit containing-code limits.
They do not certify a seeded PRNG or a downstream adaptive policy.
"""

from fractions import Fraction


def alphabet_size(size):
    if type(size) is not int or size < 2 or size > 256 or size & (size - 1):
        raise ValueError('A power-of-two alphabet between2 and256 is required')
    return size


def phase_code(phase_units, dither, size=256):
    """Quantize a=phase_units/size; negative integer // means floor."""
    alphabet_size(size)
    if type(phase_units) is not int or type(dither) is not int:
        raise ValueError('Exact integer phase and dither required')
    if not -size // 2 <= dither < size // 2:
        raise ValueError('Dither is outside the complete signed alphabet')
    if abs(phase_units) > 126 * size:
        raise ValueError('Containing headroom failed; clipping is forbidden')
    return (phase_units + dither + size // 2) // size


def coefficient_code(coefficient, shift, dither, size=256):
    alphabet_size(size)
    if type(coefficient) is not int or type(shift) is not int or not 0 <= shift <= size.bit_length() - 1:
        raise ValueError('Integer coefficient and compatible nonnegative POT shift required')
    return phase_code(coefficient * (size >> shift), dither, size)


def decoded(code, dither, step, size=256):
    """Exact-real reference only; Fraction is not a proposed runtime unit."""
    alphabet_size(size)
    return Fraction(step) * (code - Fraction(dither, size) - Fraction(1, 2 * size))


def normalized_moments(size=256):
    alphabet_size(size)
    variance = Fraction(size * size - 1, 12 * size * size)
    fourth = Fraction(3 * size ** 4 - 10 * size * size + 7, 240 * size ** 4)
    return variance, fourth
