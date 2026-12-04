"""Information retention, BF16 extremes and late-grid equivalence checks."""

from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bf16_quantizer_storage import decode, encode


def values(raw):
    return (np.asarray(raw, dtype=np.uint32) << 16).view(np.float32)


def test_every_bf16_header_has_a_strict_zero_rounding_margin_for_discarded_tail():
    header = np.arange(1, 0x7F80, dtype=np.uint32)
    discarded = values(np.maximum(header.astype(np.int32) - 1023, 0))
    maximum = values(header)
    # BF16 values are exactly representable in binary64; Fraction verifies
    # the inequality without trusting a rounded ratio at its boundary.
    for x, a in zip(discarded, maximum):
        assert Fraction(float(x)) * 32768 <= Fraction(float(a)) * 129
    assert Fraction(129 * 127, 32768) < Fraction(1, 2)


def test_all_finite_bf16_patterns_round_trip_in_lossless_mode():
    raw = np.arange(65536, dtype=np.uint32)
    raw = raw[(raw & 0x7FFF) < 0x7F80]
    source = np.zeros((len(raw), 32), dtype=np.float32)
    source[:, 0] = values(raw)
    source[:, -1] = np.maximum(np.abs(source[:, 0]), np.float32(127))
    restored = decode(encode(source, lossless=True))
    assert restored.tobytes() == source.tobytes()
    compact = decode(encode(source))
    keep = compact != 0
    assert compact[keep].tobytes() == source[keep].tobytes()
    for bits in range(2, 9):
        exact = source.max(axis=1).astype(np.float64) / (2 ** (bits - 1) - 1)
        scales = exact.astype(np.float32)
        scales = np.where(
            scales.astype(np.float64) < exact,
            np.nextafter(scales, np.float32(np.inf)),
            scales,
        )
        direct = np.rint(source / scales[:, None]).astype(np.int16)
        later = np.rint(compact / scales[:, None]).astype(np.int16)
        assert direct.tobytes() == later.tobytes()


def test_nonbinary_grid_distinguishes_values_with_same_old_continuation_state():
    source = np.zeros((2, 32), dtype=np.float32)
    source[:, 0] = [0.5625, 0.56640625]
    source[:, -1] = 127
    q = np.rint(source[:, 0]).astype(np.int32)
    side = source[:, 0] > q
    assert q.tolist() == [1, 1] and side.tolist() == [False, False]
    direct = np.rint(source[:, 0] / np.float32(1.125)).astype(np.int16)
    assert direct.tolist() == [0, 1]
    restored = decode(encode(source))
    assert np.rint(restored[:, 0] / np.float32(1.125)).tolist() == [0, 1]


def test_packed_size_accounts_for_actual_headers_offsets_and_tail_bytes():
    source = np.zeros((1, 256), dtype=np.float32)
    source[0, ::32] = 127
    compact = encode(source)
    assert compact.payload.shape == (1, 8, 44)
    assert compact.payload_bytes == 368
    source[0, 1] = np.float32(2**-20)
    source[0, 2] = np.float32(-0.0)
    lossless = encode(source, lossless=True)
    assert lossless.payload_bytes == 368 + 4 * 9 + 2 * 2
    assert decode(lossless).tobytes() == source.tobytes()
    bad = replace(lossless, tail_offsets=lossless.tail_offsets.copy())
    bad.tail_offsets[-1] += 1
    with pytest.raises(ValueError, match="tail offsets"):
        decode(bad)


def test_finer_grid_or_raw_consumer_is_outside_quantizer_only_contract():
    source = np.zeros((1, 32), dtype=np.float32)
    source[0, 0], source[0, -1] = 2**-20, 127
    restored = decode(encode(source))
    assert restored[0, 0] == 0 and source[0, 0] != 0
    assert np.rint(source[0, 0] / np.float32(2**-20)) != np.rint(
        restored[0, 0] / np.float32(2**-20)
    )
