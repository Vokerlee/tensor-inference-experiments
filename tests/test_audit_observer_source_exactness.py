"""Exact replay controls independent of the producer's bit predicate."""

from fractions import Fraction as F
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_observer_source_exactness import nearest, word_value


def test_signed_halfway_rounding_uses_even_integer():
    for value, expected in ((F(1, 2), 0), (F(3, 2), 2), (F(-1, 2), 0), (F(-3, 2), -2), (F(-5, 2), -2)):
        assert nearest(value) == expected


def test_bf16_word_value_and_fine_grid_membership():
    assert word_value(0) == word_value(32768) == 0
    assert word_value(127 * 128) == 1
    assert word_value(127 * 128 + 1) == F(129, 128)
    assert word_value(32768 + 127 * 128 + 1) == -F(129, 128)
    assert (word_value(127 * 128 + 1) / F(1, 64)).denominator == 2
