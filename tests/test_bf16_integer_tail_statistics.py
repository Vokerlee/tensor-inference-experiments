"""Exact BF16 domain, conservative table rounding and integer group alignment."""

from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bf16_integer_tail_statistics import (
    MAX_UNITS,
    combine,
    decode,
    encode,
    scaled_value,
    square_table,
)
from rms_norm_audit import exact_squared_norm


@pytest.mark.parametrize("bits", [0, 1, 3, 7])
def test_all_finite_maxima_largest_tail_and_uint16_bound(bits):
    for start in range(0, 0x7F80, 512):
        maximum = np.arange(start, min(start + 512, 0x7F80), dtype=np.uint16)
        cutoff = np.maximum(maximum.astype(np.int32) - 1023, 0).astype(np.uint16)
        words = np.broadcast_to(cutoff[:, None], (len(maximum), 32)).copy()
        words[:, 0] = maximum
        source = (words.astype(np.uint32) << 16).view(np.float32)
        units = encode(source, mantissa_bits=bits)
        power = decode(units, maximum[:, None])
        reference = np.maximum(maximum >> 7, 1).astype(np.int32)
        # Largest discardable value is at most p/128 for every BF16 header.
        largest = (cutoff.astype(np.uint32) << 16).view(np.float32)
        assert np.all(
            largest.astype(np.float64)
            <= np.ldexp(np.ones(len(maximum)), reference - 134)
        )
        assert units.dtype == np.uint16 and units.max() <= MAX_UNITS == 63488
        for value, tail in zip(power[:, 0], largest, strict=True):
            assert Fraction(float(value)) >= 31 * Fraction(float(tail)) ** 2


def test_subnormal_tail_and_huge_maximum_need_no_fp32_domain_flag():
    words = np.zeros((2, 32), dtype=np.uint32)
    words[:, 0] = [0x7F7F, 0x0600]
    words[:, 1:] = np.array([1, 128], dtype=np.uint32)[:, None]
    source = (words << 16).view(np.float32)
    units = encode(source)
    powers = decode(units, words[:, :1].astype(np.uint16))
    for row, bound in zip(source, powers[:, 0], strict=True):
        assert Fraction(float(bound)) >= exact_squared_norm(row[1:])


def test_integer_group_alignment_with_extreme_exponent_gaps():
    maxima = np.array(
        [[0x7F7F, 128, 0, 0x3F80, 0x4000, 0x4100, 0x4200, 0x4300]], dtype=np.uint16
    )
    units = np.array([[1, 63488, 0, 3, 7, 11, 0, 15]], dtype=np.uint16)
    total, exponent = combine(units, maxima)
    bound = scaled_value(total, exponent)
    exact_cells = sum(Fraction(float(v)) for v in decode(units, maxima).ravel())
    assert Fraction(float(bound.item())) >= exact_cells
    assert total.dtype == np.uint32 and exponent.dtype == np.uint8
    assert total.item() == 6


def test_tables_zero_cells_and_invalid_contracts():
    assert len(square_table(3)) == 17
    assert square_table(3).dtype == np.uint32
    assert not square_table(3).flags.writeable
    zero = np.zeros((1, 256), dtype=np.float32)
    units = encode(zero)
    assert not units.any()
    for invalid in (-1, 8, True, 2.5):
        with pytest.raises(ValueError):
            encode(zero, mantissa_bits=invalid)
    with pytest.raises(ValueError):
        combine(units, np.zeros_like(units), cells=3)
