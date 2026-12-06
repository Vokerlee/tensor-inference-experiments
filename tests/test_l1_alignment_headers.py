"""Independent rational checks of the code-only additional-error certificate."""

from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from l1_alignment_headers import ZERO, certificate, fields, packets, select


def power(exponent):
    return Fraction(2) ** int(exponent)


def rounded(value, exponent, reference):
    shift = reference - exponent
    if shift <= 0:
        return int(value) << -shift
    magnitude, remainder = divmod(abs(int(value)), 1 << shift)
    magnitude += remainder > (1 << (shift - 1)) or (
        remainder == (1 << (shift - 1)) and magnitude % 2 == 1
    )
    return magnitude if value >= 0 else -magnitude


@pytest.mark.parametrize("seed", range(12))
def test_accepted_choices_bound_actual_alignment_with_rationals(seed):
    rng = np.random.default_rng(seed)
    codes = rng.integers(-127, 128, (4, 128), dtype=np.int16).astype(np.int8)
    codes[:, 0] = 127
    exponents = rng.integers(-12, 12, 4, dtype=np.int32)
    if seed == 0:
        exponents = np.array([-139, -100, 0, 122], np.int32)
    headers = packets(codes, exponents)
    energy = sum(
        int(q) ** 2 * power(2 * e)
        for row, e in zip(codes, exponents, strict=True)
        for q in row
    )
    for h in range(7):
        bound = certificate(headers, h)
        reference = bound.reference_exponent
        error = sum(
            (rounded(q, int(e), reference) * power(reference) - int(q) * power(e)) ** 2
            for row, e in zip(codes, exponents, strict=True)
            for q in row
        )
        anchor = int(exponents.max())
        assert bound.energy_lower_q32 * power(2 * anchor - 32) <= energy
        assert error <= bound.alignment_upper_q32 * power(2 * anchor - 32)
        for p in (1, 3, 5, 8, 15):
            if bound.accepts(p):
                assert error <= energy * power(-2 * p)
    for p in (3, 5, 8):
        selected, _ = select(headers, p)
        assert selected == next(
            (h for h in range(7) if certificate(headers, h).accepts(p)), -1
        )


def test_zero_packet_and_exact_alignment():
    codes = np.zeros((2, 128), np.int8)
    exponents = np.array([-139, 122], np.int32)
    header = packets(codes, exponents)
    assert np.all(fields(header)[1] == ZERO)
    assert select(header, 15)[0] == 0
    codes[:] = 127
    header = packets(codes, np.array([4, 4], np.int32))
    assert select(header, 15)[0] == 0
    assert certificate(header, 0).alignment_upper_q32 == 0


@pytest.mark.parametrize("exponent", [-140, 123, 512])
def test_invalid_exponent_never_wraps(exponent):
    with pytest.raises(ValueError):
        packets(np.full((1, 128), 127, np.int8), np.array([exponent], np.int32))


def test_reserved_bits_invalid_codes_and_tolerance():
    codes = np.full((1, 128), 127, np.int8)
    header = packets(codes, np.zeros(1, np.int32))
    with pytest.raises(ValueError):
        fields(header | np.uint16(8192))
    with pytest.raises(ValueError):
        packets(np.ones_like(codes), np.zeros(1, np.int32))
    codes[0, 0] = -128
    with pytest.raises(ValueError):
        packets(codes, np.zeros(1, np.int32))
    with pytest.raises(ValueError):
        select(header, 0)


def test_known_peak_floor_and_dense_l1_bound_are_complementary():
    codes = np.zeros((1, 128), np.int8)
    codes[0, 0] = 64
    e = np.zeros(1, np.int32)
    assert certificate(packets(codes, e), 0).energy_lower_q32 == 64**2 * 2**32
    codes[:] = 127
    assert certificate(packets(codes, e), 0).energy_lower_q32 == 2**19 * 2**32


def test_combined_bounds_dominate_the_same_exponent_only_control():
    from producer_headroom_headers import pack
    from winograd_headroom_policy import certificate as energy_certificate

    rng = np.random.default_rng(413)
    for _ in range(12):
        q = rng.integers(-127, 128, (8, 128), dtype=np.int16).astype(np.int8)
        q[rng.random(q.shape) < 0.8] = 0
        q[:, 0] = 64
        e = rng.integers(-12, 12, 8, dtype=np.int32)
        l1 = packets(q, e)
        energy_log = np.array(
            [int(sum(int(x) ** 2 for x in row)).bit_length() - 1 for row in q], np.int32
        )
        old = pack(e, energy_log, np.zeros(8, np.int32))
        for h in range(7):
            bound = certificate(l1, h)
            baseline = energy_certificate(old, h, mode="exponent-only")
            assert bound.energy_lower_q32 >= baseline.energy_lower_q32
            assert bound.alignment_upper_q32 <= baseline.alignment_error_upper_q32
