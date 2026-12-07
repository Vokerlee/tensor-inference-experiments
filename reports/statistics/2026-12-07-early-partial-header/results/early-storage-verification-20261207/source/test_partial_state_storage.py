from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from partial_state_storage import decode, encode


def test_fp32_storage_is_exact_and_payload_does_not_alias_writer():
    x = np.random.default_rng(42).normal(size=(3, 128)).astype(np.float32)
    x[0, 0] = -0.0
    stored = encode(x, mode="fp32")
    np.testing.assert_array_equal(decode(stored).view(np.uint32), x.view(np.uint32))
    x[:] = 0
    assert np.any(decode(stored) != 0)
    assert stored.metadata_bytes == 0


def test_scaled_fp16_handles_large_and_tiny_rows_without_calibration():
    x = np.ones((3, 128), np.float32)
    x[0] *= np.float32(70000)
    x[1] *= np.float32(2**-130)
    x[2] = 0
    stored = encode(x, mode="scaled-fp16")
    restored = decode(stored)
    np.testing.assert_allclose(restored[:2], x[:2], rtol=0.001, atol=0)
    np.testing.assert_array_equal(restored[2], 0)
    assert stored.payload.nbytes == x.size * 2 and stored.metadata_bytes == 6


def test_fp16_overflow_is_rejected_without_an_unpriced_raw_escape():
    x = np.full((1, 128), 70000, np.float32)
    with pytest.raises(OverflowError):
        encode(x, mode="fp16")


def test_each_stored_prefix_changes_recurrence_not_just_final_conversion():
    a = np.full((1, 128), 2048, np.float32)
    fp32 = a + np.float32(1)
    for _ in range(3):
        fp32 += np.float32(1)
    half = a.copy()
    for _ in range(4):
        half = decode(encode(half + np.float32(1), mode="fp16"))
    np.testing.assert_array_equal(fp32, 2052)
    np.testing.assert_array_equal(half, 2048)


def test_bf16_nearest_even_and_signed_zero_match_known_words():
    x = np.zeros((1, 128), np.float32)
    x[0, :3] = [-0.0, 1.00390625, 1.01171875]
    stored = encode(x, mode="bf16")
    assert stored.payload[0, :3].tolist() == [0x8000, 0x3F80, 0x3F82]
    assert np.signbit(decode(stored)[0, 0])
