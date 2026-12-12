"""Exact scalar prototype for a declared non-finer dyadic quantization menu.

Integer arithmetic here is a software correctness model. This storage state
does not preserve arbitrary scales, mixing consumers or original activations.
"""

from dataclasses import dataclass


def integer(value, *, minimum=None):
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError("an integer in the declared domain is required")
    return value


def nearest(numerator: int, denominator: int) -> int:
    """Round an exact rational to nearest integer, with ties to even."""
    integer(numerator)
    integer(denominator, minimum=1)
    quotient, remainder = divmod(abs(numerator), denominator)
    increment = 2 * remainder > denominator or (
        2 * remainder == denominator and quotient % 2 == 1
    )
    rounded = quotient + increment
    return -rounded if numerator < 0 else rounded


@dataclass(frozen=True)
class Carrier:
    code: int
    bit: int

    def __post_init__(self):
        integer(self.code)
        integer(self.bit)
        if abs(self.code) > 127 or self.bit not in (0, 1):
            raise ValueError("the state requires a symmetric INT8 code and one bit")
        if self.code == 0 and self.bit:
            raise ValueError("zero uses the canonical continuation bit zero")


def critical_level(code: int) -> int:
    integer(code)
    if not code:
        raise ValueError("zero has no coarse midpoint")
    magnitude = abs(code)
    return (magnitude & -magnitude).bit_length()


def encode(numerator: int, denominator: int) -> Carrier:
    integer(numerator)
    integer(denominator, minimum=1)
    if abs(numerator) > 127 * denominator:
        raise ValueError("initial clipping is outside the containing-source contract")
    code = nearest(numerator, denominator)
    if code == 0:
        return Carrier(0, 0)
    residual = numerator - code * denominator
    lower = code // (1 << critical_level(code))
    bit = int(residual > 0 or (residual == 0 and lower % 2 == 1))
    return Carrier(code, bit)


def query(state: Carrier, level: int, limit: int | None = None) -> int:
    integer(level, minimum=0)
    if limit is not None:
        integer(limit, minimum=1)
    if level >= 8 or state.code == 0:
        result = 0
    elif level == 0:
        result = state.code
    elif level == critical_level(state.code):
        result = state.code // (1 << level) + state.bit
    else:
        result = nearest(state.code, 1 << level)
    return result if limit is None else max(-limit, min(limit, result))


def recode(state: Carrier, level: int) -> Carrier:
    """Replace the state without clipping, preserving only further coarsenings."""
    code = query(state, level)
    if code == 0:
        return Carrier(0, 0)
    center = code << level
    bit = state.bit if state.code == center else int(state.code > center)
    return Carrier(code, bit)
