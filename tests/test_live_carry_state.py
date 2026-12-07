from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from live_carry_state import DELTA, decode_high, encode, packets, receive


def test_exact_reuse_survives_zero_bypass_without_reusing_it_as_output():
    high = np.zeros((4, 8), np.int8)
    high[[0, 2, 3], 2] = 1
    formats = np.array([1, 0, 2, 3], np.uint8)
    encoded = encode(high, formats)
    assert encoded.statistics["exact_reuse_rows"] == 2
    assert encoded.statistics["emitted_entries"] == 1
    rebuilt, raw_formats = decode_high(encoded, 8)
    np.testing.assert_array_equal(rebuilt, high)
    np.testing.assert_array_equal(raw_formats, formats)
    weights = np.arange(-8, 8, dtype=np.int8).reshape(8, 2)
    result, _ = receive(encoded, weights)
    np.testing.assert_array_equal(
        result, high.astype(np.int64) @ weights.astype(np.int64)
    )
    assert not result[1].any()


def test_signed_magnitude_four_delta_and_cold_restart_validation():
    high = np.zeros((2, 256), np.int8)
    high[:, :4] = [[2, -2, 1, -1], [-2, -2, 1, -1]]
    encoded = encode(high, np.ones(2, np.uint8))
    stream = list(packets(encoded))
    assert stream[1] == (1 | DELTA, ((0, -4),))
    np.testing.assert_array_equal(decode_high(encoded, 256)[0], high)
    weights = np.full((256, 128), -128, np.int8)
    result, audit = receive(encoded, weights)
    np.testing.assert_array_equal(
        result, high.astype(np.int64) @ weights.astype(np.int64)
    )
    assert audit["maximum_integer_intermediate"] <= 3072
    first_size = 2 + 2 * len(stream[0][1])
    partial = replace(encoded, payload=encoded.payload[first_size:], rows=1)
    with pytest.raises(ValueError, match="seed"):
        receive(partial, weights)


def test_random_stream_packet_round_trip_and_fixed_weight_integer_oracle():
    rng = np.random.default_rng(591)
    for _ in range(20):
        high = np.zeros((32, 256), np.int8)
        for row in range(len(high)):
            if row and rng.random() < 0.4:
                high[row] = high[row - 1]
            else:
                indices = rng.choice(256, size=int(rng.integers(0, 5)), replace=False)
                high[row, indices] = rng.choice([-2, -1, 1, 2], len(indices))
        formats = rng.integers(0, 4, len(high), dtype=np.uint8)
        encoded = encode(high, formats)
        assert encoded.statistics["emitted_entries"] <= np.count_nonzero(high)
        assert encoded.payload.nbytes <= 2 * len(high) + 2 * np.count_nonzero(high)
        rebuilt, restored_formats = decode_high(encoded, 256)
        np.testing.assert_array_equal(rebuilt, high)
        np.testing.assert_array_equal(restored_formats, formats)
        weights = rng.integers(-128, 128, (256, 128), dtype=np.int16).astype(np.int8)
        actual, _ = receive(encoded, weights)
        expected = high.astype(np.int64) @ weights.astype(np.int64)
        np.testing.assert_array_equal(actual, expected)


def test_truncated_and_reserved_mode_packets_are_rejected():
    high = np.zeros((1, 8), np.int8)
    encoded = encode(high, np.zeros(1, np.uint8))
    with pytest.raises(ValueError, match="truncated"):
        list(packets(replace(encoded, payload=encoded.payload[:1])))
    with pytest.raises(ValueError, match="invalid"):
        list(packets(replace(encoded, payload=np.array([4, 0], np.uint8))))


def test_magnitude_three_cost_tie_uses_direct_packet():
    high = np.zeros((2, 8), np.int8)
    high[:, :2] = [[2, 1], [-1, 1]]
    encoded = encode(high, np.ones(2, np.uint8))
    # A one-entry delta of magnitude3 costs two simple shift-adds.
    assert list(packets(encoded))[1] == (1, ((0, -1), (1, 1)))
    assert encoded.statistics["shift_add_vector_operations"] == 4
