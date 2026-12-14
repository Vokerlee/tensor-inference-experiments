"""Fraction reference for the frozen bounded native-filter experiment.

Rounding uses ordered native words and midpoint comparisons. The independent
auditor must use its own integer arithmetic and must not import this module.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache


def power(exponent):
    return Fraction(1 << exponent) if exponent >= 0 else Fraction(1, 1 << -exponent)


@dataclass(frozen=True)
class Format:
    precision: int
    bias: int

    @property
    def unit(self):
        return self.bias << (self.precision - 1)

    @lru_cache(maxsize=131072)
    def value(self, word):
        if not 0 <= word <= self.unit:
            raise ValueError("Reference word lies outside [0, 1]")
        exponent, fraction = divmod(word, 1 << (self.precision - 1))
        significand = fraction if exponent == 0 else (1 << (self.precision - 1)) + fraction
        return significand * power(max(exponent, 1) - self.bias - self.precision + 1)

    @lru_cache(maxsize=131072)
    def rounded(self, value):
        if not 0 <= value <= 1:
            raise ValueError("Reference rounding lies outside the declared domain")
        low, high = 0, self.unit
        while low < high:
            middle = (low + high + 1) // 2
            if self.value(middle) <= value:
                low = middle
            else:
                high = middle - 1
        if self.value(low) == value:
            return low
        distance = 2 * value - self.value(low) - self.value(low + 1)
        return low + (distance > 0 or (distance == 0 and low % 2 == 1))

    def step(self, word, mode, observation, lower_power):
        left = self.value(self.rounded(self.value(word) / 2))
        right = self.value(self.rounded(Fraction(observation) / 2))
        result = self.rounded(left + right)
        value = self.value(result)
        if value <= power(-lower_power):
            mode = 0
        elif value >= Fraction(1, 2):
            mode = 1
        return result, mode


CONTRACTS = (
    ("custom-p3-h3", 3, 3, 6),
    ("custom-p4-h3", 4, 3, 7),
    ("custom-p5-h3", 5, 3, 8),
    ("custom-p8-h3", 8, 3, 11),
    ("custom-p4-h2", 4, 2, 7),
    ("custom-p8-h7", 8, 7, 11),
    ("bf16-h3", 8, 3, 127),
)
