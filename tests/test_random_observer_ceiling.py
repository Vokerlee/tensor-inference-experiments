from fractions import Fraction as F
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from random_observer_ceiling import information_floor, possible


def test_sticky_tail_controls_sampling_and_zero_is_skipped():
    assert information_floor([64, 2, 4, 6], [-32768, 0, 0, 0]) == (0, 0, 0)
    assert information_floor([1, 33], [2, 1]) == (2, F(5, 4), F(3, 512))


def test_squared_boundary_and_negative_remaining_allowance():
    assert possible(2, 0, F(2, 7), 0, 1)
    assert not possible(2, 0, F(2, 7) + F(1, 1000), 0, 1)
    assert not possible(2, 2, 0, 0, 1)


def test_relative_zero_and_sign_and_exact_tail():
    assert not possible(0, 0, 0, 0, 1)
    assert possible(-2, 0, F(2, 7), 0, 1)
    assert possible(1, 0, 0, 0, F(1, 1000))


def test_invalid_domains_fail_closed():
    for flags, units in (([1], []), ([65], [-32768]), ([1], [-32768]), ([128], [0])):
        with pytest.raises(ValueError):
            information_floor(flags, units)
    for values in ((1, -1, 0, 0, 1), (1, 0, -1, 0, 1), (1, 0, 0, -1, 1), (1, 0, 0, 0, 0)):
        with pytest.raises(ValueError):
            possible(*values)
