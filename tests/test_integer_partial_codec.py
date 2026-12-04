"""Signed-range, byte-order and framing controls for lossless partial storage."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from integer_partial_codec import HEADER, MAGIC, decode, encode, widths


def test_exhaustive_int16_domain_roundtrip():
    values = np.arange(-(1 << 15), 1 << 15, dtype=np.int32).reshape(-1, 128)
    exponents = np.arange(len(values), dtype=np.int16) - 256
    encoded = encode(values, exponents)
    actual, exponent = decode(encoded)
    np.testing.assert_array_equal(actual, values)
    np.testing.assert_array_equal(exponent, exponents)
    assert len(encoded) == HEADER.size + len(values) * (3 + 256)


def test_int24_boundaries_negative_one_and_zero_classes():
    values = np.array(
        [
            [0, 0, 0, 0],
            [-32768, 32767, -1, 1],
            [-(1 << 23), (1 << 23) - 1, -32769, 32768],
        ],
        dtype=np.int32,
    )
    exponents = np.array([-32768, 0, 32767], dtype=np.int16)
    encoded = encode(values, exponents)
    actual, exponent = decode(encoded)
    np.testing.assert_array_equal(actual, values)
    np.testing.assert_array_equal(exponent, exponents)
    assert widths(values).tolist() == [0, 16, 24]
    assert len(encoded) == HEADER.size + 9 + 8 + 12


def test_random_int24_vectors_roundtrip():
    random = np.random.default_rng(20261204)
    values = random.integers(-(1 << 23), 1 << 23, (257, 128), dtype=np.int32)
    exponents = random.integers(-250, 250, 257, dtype=np.int16)
    actual, exponent = decode(encode(values, exponents))
    np.testing.assert_array_equal(actual, values)
    np.testing.assert_array_equal(exponent, exponents)


def test_invalid_ranges_and_malformed_streams_are_rejected():
    values = np.ones((1, 128), dtype=np.int32)
    exponents = np.zeros(1, dtype=np.int16)
    encoded = encode(values, exponents)
    wrong_tag = bytearray(encoded)
    wrong_tag[HEADER.size] = 17
    for invalid in (b"", encoded[:5], encoded[:-1], encoded + b"x", bytes(wrong_tag)):
        with pytest.raises(ValueError):
            decode(invalid)
    values[0, 0] = 1 << 23
    with pytest.raises(ValueError):
        encode(values, exponents)


def test_zero_run_header_cannot_trigger_an_unbounded_allocation():
    oversized = HEADER.pack(MAGIC, 1000, 65535) + b"\x00" * 3000
    with pytest.raises(ValueError, match="element limit"):
        decode(oversized)
