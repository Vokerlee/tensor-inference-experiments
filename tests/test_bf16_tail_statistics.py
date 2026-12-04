"""Independent exact-dyadic checks of positive tail power and domain fallbacks."""

from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bf16_tail_statistics import energy_upper, header_upper, sum_upper_coefficient
from rms_norm_audit import exact_squared_norm


def test_sum_coefficient_is_strictly_conservative():
    gamma = Fraction(32, (1 << 24) - 32)
    assert Fraction(float(sum_upper_coefficient())) >= 1 / (1 - gamma)


def test_all_finite_maxima_and_tail_boundaries_against_exact_rationals():
    for start in range(0, 0x7F80, 512):
        header = np.arange(start, min(start + 512, 0x7F80), dtype=np.uint32)
        base = np.maximum(header.astype(np.int32) - 1023, 0).astype(np.uint32)
        raw = np.zeros((len(header), 32), dtype=np.uint32)
        raw[:, 0] = header
        raw[:, 1:17] = base[:, None] | 0x8000
        raw[:, 17:31] = base[:, None] // 2
        source = (raw << 16).view(np.float32)
        source_tail = source.copy()
        source_tail[:, 0] = 0
        for bound in (energy_upper(source), header_upper(source)):
            for value, valid, tail in zip(
                bound.value[:, 0], bound.valid[:, 0], source_tail
            ):
                if valid:
                    assert Fraction(float(value)) >= exact_squared_norm(tail)


@pytest.mark.parametrize("exponent", [-126, -70, 0, 60, 118])
def test_tail_power_is_not_silently_zero_on_underflow_or_overflow(exponent):
    source = np.zeros((1, 32), dtype=np.float32)
    source[0, 0] = np.float32(2.0**exponent)
    source[0, -1] = np.float32(2.0 ** min(exponent + 10, 126))
    power = energy_upper(source)
    if exponent in (-126, -70, 118):
        assert not power.valid.item()
        assert power.value.item() == 0
    else:
        assert power.valid.item()
        assert Fraction(float(power.value.item())) >= Fraction(float(source[0, 0])) ** 2


def test_extreme_retained_values_do_not_invalidate_an_empty_tail():
    # Squaring retained values would underflow/overflow, but no such squares
    # belong to this statistic. Subnormal maxima can retain all nonzero bits.
    source = np.zeros((2, 32), dtype=np.float32)
    source[:, -1] = [np.float32(2**-130), np.float32(2**126)]
    bound = energy_upper(source)
    assert bound.valid.all() and not bound.value.any()


def test_exact_disjoint_support_identity_and_zero_cells():
    from bf16_quantizer_storage import decode, encode

    source = np.zeros((1, 32), dtype=np.float32)
    source[0, :4] = [127, 0.125, -0.25, 1.5]
    compact = decode(encode(source))
    q = np.rint(source).astype(np.int32)
    squared = lambda x: sum(Fraction(float(v)) ** 2 for v in x.ravel())
    exact_tail = squared(source - compact)
    assert squared(source - q) == squared(compact - q) + exact_tail
    assert Fraction(float(energy_upper(source).value.item())) >= exact_tail
    assert Fraction(float(header_upper(source).value.item())) >= exact_tail
    zeros = np.zeros((2, 32), dtype=np.float32)
    for bound in (energy_upper(zeros), header_upper(zeros)):
        assert bound.valid.all() and not bound.value.any()
