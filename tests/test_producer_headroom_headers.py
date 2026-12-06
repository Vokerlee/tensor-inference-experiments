from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from producer_grid import quantize
from producer_headroom_headers import ERROR_NUMERATORS, fields, pack, statistics


def encode(values):
    grid = quantize(torch.from_numpy(values[:, :, None, None]), group=128, spatial=1)
    return grid.codes.numpy()[:, :, 0, 0], grid.exponents.numpy()[:, 0, 0, 0]


def test_all_finite_bf16_single_value_cells_match_existing_quantizer():
    words = np.arange(65536, dtype=np.uint32)
    words = words[((words >> 7) & 255) != 255]
    seen = []
    for first in range(0, len(words), 512):
        part = words[first : first + 512]
        values = np.zeros((len(part), 128), np.float32)
        values[:, 0] = (part << 16).view(np.float32)
        codes, exponents = encode(values)
        stat = statistics(values, codes, exponents)
        e, logarithm, buckets = fields(stat.packets)
        np.testing.assert_array_equal(e, exponents)
        seen.extend(e[values[:, 0] != 0].tolist())
        for i in range(len(part)):
            x = Fraction(float(values[i, 0])) / Fraction(2) ** int(e[i])
            residual = abs(x - int(codes[i, 0]))
            q8 = -((-residual.numerator * 256) // residual.denominator)
            assert stat.residual_q8_squared_upper[i] == q8**2
            assert residual**2 <= Fraction(ERROR_NUMERATORS[buckets[i]], 16)
            energy = int(codes[i, 0]) ** 2
            assert logarithm[i] == (energy.bit_length() - 1 if energy else 31)
    assert min(seen) == -139 and max(seen) == 122


def test_mixed_cells_bound_exact_rational_quantization_error():
    rng = np.random.default_rng(411)
    word = rng.integers(0, 65536, size=(128, 128), dtype=np.uint32)
    word[((word >> 7) & 255) == 255] = 0
    values = (word << 16).view(np.float32)
    codes, exponents = encode(values)
    stat = statistics(values, codes, exponents)
    _, logarithm, buckets = fields(stat.packets)
    for row in range(len(values)):
        error = sum(
            (Fraction(float(x)) / Fraction(2) ** int(exponents[row]) - int(q)) ** 2
            for x, q in zip(values[row], codes[row])
        )
        assert error <= Fraction(int(stat.residual_q8_squared_upper[row]), 65536)
        assert (
            stat.residual_q8_squared_upper[row] <= ERROR_NUMERATORS[buckets[row]] * 4096
        )
        assert (
            1 << int(logarithm[row])
            <= stat.code_energy[row]
            < 1 << (int(logarithm[row]) + 1)
        )


def test_error_bucket_ties_and_exact_zero_are_distinct():
    values = np.ones((3, 128), np.float32)
    values[0] = 0
    values[1, 0] = 127
    values[2, 0] = 127
    values[2, 1:] = 0.5
    codes, e = encode(values)
    stat = statistics(values, codes, e)
    _, log, bucket = fields(stat.packets)
    assert log[0] == 31 and bucket[0] == bucket[1] == 0
    assert bucket[2] == 3
    assert stat.residual_q8_squared_upper[2] == 127 * 128**2


def test_packet_roundtrip_and_reserved_fields_reject():
    e = np.arange(-139, 123, dtype=np.int32)
    log = (np.arange(len(e)) % 21).astype(np.int32)
    bucket = (np.arange(len(e)) % 4).astype(np.int32)
    for old, new in zip((e, log, bucket), fields(pack(e, log, bucket))):
        np.testing.assert_array_equal(old, new)
    for a, b, c in ((-140, 0, 0), (123, 0, 0), (0, 21, 0), (0, 0, 4)):
        with pytest.raises(ValueError):
            pack(*(np.array([v], np.int32) for v in (a, b, c)))
    with pytest.raises(ValueError):
        fields(np.array([21 << 9], np.uint16))


def test_wrong_code_non_bf16_and_noncontaining_scale_reject():
    values = np.ones((1, 128), np.float32)
    codes, e = encode(values)
    for x, q, exponent in (
        (values + np.float32(0.001), codes, e),
        (values, codes + 1, e),
        (values, codes, np.array([-140], np.int32)),
        (values, np.ones_like(codes), np.array([0], np.int32)),
    ):
        with pytest.raises(ValueError):
            statistics(x, q, exponent)
