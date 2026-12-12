from fractions import Fraction as F
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from intrinsic_roundoff import certifies, defect_interval, rounded_step, trace


def test_ties_negative_values_and_binade_carry():
    assert rounded_step(F(9, 8), 3)[0] == 1
    assert rounded_step(F(11, 8), 3)[0] == F(3, 2)
    assert rounded_step(F(-11, 8), 3)[0] == F(-3, 2)
    assert rounded_step(F(15, 8), 3)[0] == 2
    _, observation = rounded_step(F(9, 8), 3)
    assert defect_interval(observation, 2) == (F(-1, 8), F(-1, 8))


def test_zero_exactness_and_nested_observations():
    assert rounded_step(0, 8)[1]["flags"] == 64
    for value in (F(1), F(129, 128), F(-517, 512), F(12345, 8192)):
        result, observation = rounded_step(value, 8)
        observation = {key: observation[key] for key in ("unit", "flags", "tail8", "sticky8")}
        previous = None
        for bits in (0, 2, 4, 8):
            interval = defect_interval(observation, bits)
            assert interval[0] <= result - value <= interval[1]
            if previous is not None:
                assert previous[0] <= interval[0] <= interval[1] <= previous[1]
            previous = interval


def test_same_grs_and_source_multiset_need_not_identify_the_reference():
    unit = F(1, 128)
    a, b = unit / 8, 5 * unit / 32
    first = [a, F(3, 2) * b] * 128
    second = [b, F(3, 2) * a] * 128
    left = trace(first, 8, initial=1)
    right = trace(second, 8, initial=1)
    assert left[0] == right[0] == [F(1)] * 257
    fields = lambda records: [(r["unit"], r["flags"]) for r in records]
    assert fields(left[1]) == fields(right[1]) == [(-7, 1)] * 256
    assert trace(first, 24, initial=1)[0][-1] == 1 + 46 * unit
    assert trace(second, 24, initial=1)[0][-1] == 1 + 44 * unit
    assert sorted([a, b] * 128) == sorted([b, a] * 128)


def test_relative_gate_is_closed_at_zero_and_rejects_invalid_domains():
    assert certifies(1, F(1, 101), F(1, 100))
    assert not certifies(0, 0, F(1, 100))
    assert not certifies(1, 1, F(1, 100))
    with pytest.raises(ValueError):
        certifies(1, -1, 1)
    with pytest.raises(ValueError):
        rounded_step(1, 25)
