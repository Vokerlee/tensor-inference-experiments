"""Finite-bit preservation, metadata cost and malformed exponent-tail controls."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bf16_exponent_storage import GROUPS, decode, encode
from bf16_exponent_storage import decode_stream, encode_stream


def test_sequential_stream_preserves_every_finite_signed_pattern_without_offsets():
    raw = np.arange(65536, dtype=np.uint32)
    raw = raw[(raw & 32767) < 0x7F80]
    source = (raw.reshape(-1, 32) << 16).view(np.float32)
    stream = encode_stream(source)
    indexed = encode(source)
    assert stream.payload_bytes == indexed.payload_bytes - indexed.offsets.nbytes
    assert decode_stream(stream).tobytes() == source.tobytes()


def test_sequential_tail_stream_is_strict_and_can_expand():
    source = np.full((2, 32), np.float32(2**-126))
    source[:, -1] = np.float32(2**120)
    stream = encode_stream(source)
    assert stream.payload_bytes > source.size * 2
    assert decode_stream(stream).tobytes() == source.tobytes()
    for bad in (stream.payload[:-1], np.r_[stream.payload, np.uint8(0)]):
        with pytest.raises(ValueError, match="truncated|trailing"):
            decode_stream(replace(stream, payload=bad))


@pytest.mark.parametrize("group", GROUPS)
def test_all_finite_signed_patterns_including_zero_and_subnormals(group):
    raw = np.arange(65536, dtype=np.uint32)
    raw = raw[(raw & 32767) < 0x7F80]
    for start in range(0, len(raw), 512):
        batch = raw[start : start + 512]
        words = np.zeros((len(batch), 256), dtype=np.uint32)
        words[:, 0] = batch
        words[:, group - 1] = 0x7F7F
        source = (words << 16).view(np.float32)
        packed = encode(source, group=group)
        assert decode(packed).tobytes() == source.tobytes()
        cells = source.size // group
        assert packed.payload_bytes == (
            3 * source.size // 2 + 6 * cells + 4 + len(packed.tails)
        )


def test_direct_window_and_tail_boundaries_preserve_raw_bits():
    raw = np.zeros((1, 32), dtype=np.uint32)
    raw[0, :7] = [127 << 7, 114 << 7, 113 << 7, 1 << 7, 127, 0x8000, 0x8001]
    source = (raw << 16).view(np.float32)
    packed = encode(source)
    assert packed.tails.tolist() == [113, 1]
    assert packed.payload_bytes == 48 + 2 + 8 + 2
    assert decode(packed).tobytes() == source.tobytes()
    bad_offsets = packed.offsets.copy()
    bad_offsets[-1] += 1
    with pytest.raises(ValueError, match="offsets"):
        decode(replace(packed, offsets=bad_offsets))
    bad_tail = packed.tails.copy()
    bad_tail[0] = 255
    with pytest.raises(ValueError, match="finite exponent"):
        decode(replace(packed, tails=bad_tail))
    bad_tail[0] = 114
    with pytest.raises(ValueError, match="direct category"):
        decode(replace(packed, tails=bad_tail))


def test_extreme_normal_plus_subnormal_needs_explicit_tail_and_can_expand():
    source = np.full((1, 32), np.float32(2**-126))
    source[0, -1] = np.float32(2**120)
    packed = encode(source)
    assert len(packed.tails) == 31 and packed.payload_bytes > source.size * 2
    assert decode(packed).tobytes() == source.tobytes()


def test_zero_cell_and_invalid_inputs():
    source = np.zeros((1, 32), dtype=np.float32)
    source[0, 0] = np.float32(-0.0)
    assert decode(encode(source)).tobytes() == source.tobytes()
    for bad in (np.nan, np.inf, np.float32(1.1)):
        source[0, 0] = bad
        with pytest.raises(ValueError):
            encode(source)
