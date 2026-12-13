"""Parameter-only regime for one declared native-interval quantizer query.

This classifier does not obtain intervals, prove source independence, or model
finite decoding and feedback. The general regime theorem is a separate claim.
"""

from dataclasses import dataclass
from fractions import Fraction as F

from cofinal_quantizer_sources import critical_grid
from word_interval_envelopes import covering, power


@dataclass(frozen=True)
class Phase:
    critical: int
    step: F
    threshold: F
    gap: F | None
    successor: F | None
    exceptional: bool
    source_maximum: F
    highest_cover: int


def classify(source, bound, tolerance, *, source_relation="full-word-interval"):
    if source_relation != "full-word-interval":
        raise ValueError("Full semantic source-word intervals are required")
    if type(bound) is not int or bound < 1 or bound % 2 == 0:
        raise ValueError("An odd positive code bound is required")
    if source.precision < bound.bit_length() + 1:
        raise ValueError("The source precision margin is required")
    tolerance = F(tolerance)
    if tolerance < 0:
        raise ValueError("A nonnegative fixed tolerance is required")
    critical = critical_grid(source, tolerance)
    step = power(critical)
    threshold = bound * step / 2
    maximum = source.largest_units * source.quantum
    gap = successor = None
    exceptional = False
    if threshold <= maximum:
        gap = max(source.quantum, step * power(bound.bit_length() - source.precision - 1))
        successor = threshold + gap
        if not source.contains(threshold) or not source.contains(successor):
            raise AssertionError("Threshold and first successor must be admitted")
        exceptional = tolerance >= step / 2 - gap
    return Phase(critical, step, threshold, gap, successor, exceptional,
                 maximum, covering(maximum, bound))
