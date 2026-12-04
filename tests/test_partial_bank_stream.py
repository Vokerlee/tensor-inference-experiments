"""Independent per-lane byte concatenation verifies carries and bit ordering."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from partial_bank_stream import (
    BankStream,
    SegmentedBanks,
    pack,
    pack_segments,
    unpack,
    unpack_segments,
)


@pytest.mark.parametrize("mode", ["adaptive", "fixed24"])
def test_bank_words_match_independent_lane_byte_strings(mode):
    values = np.array(
        [
            [32768, -32769],
            [-32768, 32767],
            [0, 0],
            [-(1 << 23), (1 << 23) - 1],
            [-1, 1],
            [32768, -1],
        ],
        dtype=np.int32,
    )
    expected_widths = [24, 16, 0, 24, 16, 24] if mode == "adaptive" else [24] * 6
    exponents = np.array([-32768, 32767, 0, 4, -4, 7], dtype=np.int16)
    stream = pack(values, exponents, mode=mode)
    for lane in range(2):
        octets = b"".join(
            int(row[lane]).to_bytes(width // 8, "little", signed=True)
            for row, width in zip(values, expected_widths, strict=True)
        )
        padded = octets + b"\x00" * ((-len(octets)) % 4)
        expected = np.frombuffer(padded, dtype="<u4")
        np.testing.assert_array_equal(stream.words[:, lane], expected)
    actual, exponent = unpack(stream)
    np.testing.assert_array_equal(actual, values)
    np.testing.assert_array_equal(exponent, exponents)


def test_mixed_128_lane_vectors_and_empty_data_stream():
    random = np.random.default_rng(20261204)
    values = random.integers(-(1 << 23), 1 << 23, (257, 128), dtype=np.int32)
    values[::2] //= 256
    values[::7] = 0
    exponents = random.integers(-250, 250, 257, dtype=np.int16)
    actual, exponent = unpack(pack(values, exponents))
    np.testing.assert_array_equal(actual, values)
    np.testing.assert_array_equal(exponent, exponents)
    zero = pack(np.zeros((3, 128), dtype=np.int32), np.zeros(3, dtype=np.int16))
    assert zero.words.shape == (0, 128)
    assert not unpack(zero)[0].any()


def test_malformed_metadata_tail_and_allocation_limits():
    stream = pack(np.full((1, 2), 1, dtype=np.int32), np.zeros(1, dtype=np.int16))
    bad_tail = stream.words.copy()
    bad_tail[0, 0] |= np.uint32(1 << 31)
    for bad in (
        BankStream(stream.words, stream.metadata + b"x"),
        BankStream(bad_tail, stream.metadata),
        BankStream(stream.words[:0], stream.metadata),
    ):
        with pytest.raises(ValueError):
            unpack(bad)
    with pytest.raises(ValueError, match="element limit"):
        unpack(stream, max_elements=1)


def test_segment_tails_and_directory_are_real_storage():
    values = np.full((8, 128), -12, dtype=np.int32)
    exponents = np.arange(8, dtype=np.int16)
    continuous = pack_segments(values, exponents, [8])
    separate = pack_segments(values, exponents, [1] * 8)
    assert len(continuous.words) == 4
    assert len(separate.words) == 8
    assert separate.offsets.tolist() == list(range(9))
    actual, exponent = unpack_segments(separate)
    np.testing.assert_array_equal(actual, values)
    np.testing.assert_array_equal(exponent, exponents)
    wrong = separate.offsets.copy()
    wrong[1] = 0
    with pytest.raises(ValueError):
        unpack_segments(
            SegmentedBanks(separate.words, separate.metadata, wrong, separate.lengths)
        )


def test_fixed_width_segments_restore_mixed_signs_without_width_tags():
    values = np.array(
        [[-8388608, 8388607], [1, -1], [32768, -32769], [0, 0]], dtype=np.int32
    )
    exponents = np.array([-10, 10, 4, 0], dtype=np.int16)
    encoded = pack_segments(values, exponents, [1, 3], mode="fixed24")
    actual, exponent = unpack_segments(encoded)
    np.testing.assert_array_equal(actual, values)
    np.testing.assert_array_equal(exponent, exponents)
