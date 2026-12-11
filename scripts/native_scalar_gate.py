"""Outward binary32 controls and exact offline generic Chernoff metadata.

This is an executable arithmetic specification, not a measured hardware unit.
Fractions and arbitrary integers prepare constants OFFLINE. Runtime methods
use normal-or-zero IEEE binary32 operations, including charged ulp steps.
"""

from collections import Counter
from fractions import Fraction
from functools import lru_cache
import math

import numpy as np


class UnsupportedArithmetic(ValueError):
    """The declared normal finite arithmetic domain does not apply."""


def rational(value):
    return Fraction.from_float(float(value))


def normal(value):
    a = np.asarray(value, dtype=np.float32)
    if not np.isfinite(a).all() or np.any((a != 0) & (np.abs(a) < np.finfo(np.float32).tiny)):
        raise UnsupportedArithmetic('Only finite normal-or-zero binary32 values supported')
    return a


def constant(value, upward):
    """OFFLINE rational descriptor conversion, never a runtime Fraction unit."""
    value = Fraction(value)
    result = np.float32(float(value))
    if not np.isfinite(result):
        raise UnsupportedArithmetic('Constant overflow')
    if (rational(result) < value if upward else rational(result) > value):
        result = np.nextafter(result, np.float32(math.inf if upward else -math.inf))
    normal(result)
    return result


def root_constant(value):
    """OFFLINE binary32 upper square root, checked against the exact rational."""
    value = Fraction(value)
    if value < 0:
        raise ValueError('Nonnegative squared descriptor required')
    result = np.float32(math.sqrt(float(value)))
    while rational(result) ** 2 < value:
        result = np.nextafter(result, np.float32(math.inf))
    normal(result)
    return result


def gamma(depth):
    if not 0 <= depth < 2 ** 24:
        raise UnsupportedArithmetic('Unsupported rounding depth')
    return Fraction(depth, 2 ** 24 - depth)


def calibration_passes(j, count, resolution, risk_denominator):
    """Exact rational Chernoff test; the probability is raised to resolution."""
    width = count * resolution
    if (count < 1 or resolution < 1 or risk_denominator <= 1 or
            not 0 <= 3 * j <= width):
        raise ValueError('Invalid lower-tail calibration domain')
    numerator = pow(width, j) * pow(2 * width, width - j)
    denominator = pow(3 * j, j) * pow(3 * (width - j), width - j)
    return numerator * pow(risk_denominator, resolution) <= denominator


@lru_cache(maxsize=32)
def calibration(count=63, risk_denominator=100, resolution=256):
    """Largest exact dyadic lower sum at the prescribed one-sided risk.

    Under the conditional iid-sign model and a fixed error matrix E,
    E exp(-theta ||Er||²) <= 2/3 + exp(-3 theta ||E||F²)/3.
    This is classical two-moment/Chernoff algebra, not a new theorem.
    """
    if resolution < 1 or resolution & (resolution - 1):
        raise ValueError('A positive power-of-two resolution is required')
    if not calibration_passes(0, count, resolution, risk_denominator):
        return dict(j=0, count=count, resolution=resolution,
                    risk_denominator=risk_denominator, lower_sum=0., enabled=False)
    lo, hi = 0, count * resolution // 3
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if calibration_passes(mid, count, resolution, risk_denominator):
            lo = mid
        else:
            hi = mid - 1
    lower = Fraction(3 * lo, resolution)
    encoded = constant(lower, False)
    if rational(encoded) != lower:
        raise UnsupportedArithmetic('Calibration scalar is not exactly binary32')
    return dict(j=lo, count=count, resolution=resolution,
                risk_denominator=risk_denominator, lower_sum=float(encoded), enabled=lo > 0)


class ScalarModel:
    """Explicit outward operations, balanced norms and primitive work counters."""

    def __init__(self):
        self.work = Counter()

    def operation(self, name, a, b=None, *, upward=True):
        a = np.float32(a)
        b = None if b is None else np.float32(b)
        normal(a)
        if b is not None:
            normal(b)
        if a < 0 or (b is not None and b < 0) or (name == 'div' and b == 0):
            raise UnsupportedArithmetic('Nonnegative finite outward operations required')
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            if name == 'add':
                value = np.float32(a + b)
                exact_zero = a == b == 0
            elif name == 'mul':
                value = np.float32(a * b)
                exact_zero = a == 0 or b == 0
            elif name == 'div':
                value = np.float32(a / b)
                exact_zero = a == 0
            elif name == 'sqrt':
                value = np.sqrt(a, dtype=np.float32)
                exact_zero = a == 0
            else:
                raise ValueError('Unknown binary32 primitive')
        self.work[name] += 1
        if not exact_zero and (value == 0 or value < np.finfo(np.float32).tiny):
            raise UnsupportedArithmetic('Primitive underflow')
        normal(value)
        if exact_zero:
            return np.float32(0)
        self.work['ulp_step'] += 1
        value = np.nextafter(value, np.float32(math.inf if upward else -math.inf))
        normal(value)
        return value

    def norm(self, values):
        """Enclose exact norm via positive products and a balanced sum tree."""
        a = normal(values).reshape(-1)
        if not a.size:
            raise ValueError('Nonempty reduction required')
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            squares = a * a
        if np.any((a != 0) & (squares == 0)):
            raise UnsupportedArithmetic('Norm square underflow')
        normal(squares)
        self.work['norm_input_read_bytes'] += a.nbytes
        self.work['mul'] += a.size
        self.work['reduction_scratch_write_bytes'] += squares.nbytes
        self.work['reduction_scratch_read_bytes'] += squares.nbytes
        level = squares
        while len(level) > 1:
            pairs = len(level) // 2
            joined = level[:2 * pairs:2] + level[1:2 * pairs:2]
            normal(joined)
            self.work['add'] += pairs
            level = np.r_[joined, level[-1:]] if len(level) % 2 else joined
            self.work['reduction_scratch_write_bytes'] += level.nbytes
            self.work['reduction_scratch_read_bytes'] += level.nbytes
        depth = 1 + (a.size - 1).bit_length()
        g = gamma(depth)
        low2 = self.operation('div', level[0], constant(1 + g, True), upward=False)
        high2 = self.operation('div', level[0], constant(1 - g, False))
        return (self.operation('sqrt', low2, upward=False),
                self.operation('sqrt', high2))

    def gate(self, observation, observation_radius, kernel_radius, low_norm,
             table, tolerance):
        """A fixed-count post-candidate test; no runtime reference GEMM."""
        if not table['enabled'] or low_norm <= 0:
            return False, np.float32(math.inf), np.float32(0)
        _, obs_upper = self.norm(observation)
        observed = self.operation('add', obs_upper, observation_radius)
        squared = self.operation('mul', observed, observed)
        statistical = self.operation('sqrt', self.operation('div', squared, table['lower_sum']))
        lhs = self.operation('add', statistical, kernel_radius)
        eps = Fraction(tolerance)
        rhs = self.operation('mul', constant(eps / (1 + eps), False), low_norm, upward=False)
        self.work['compare'] += 1
        return bool(lhs <= rhs and rhs > 0), lhs, rhs
