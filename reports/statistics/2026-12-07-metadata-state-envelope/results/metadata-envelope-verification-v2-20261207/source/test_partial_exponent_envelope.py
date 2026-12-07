from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from early_partial_header import predict, prepare_weight_bound
from partial_exponent_envelope import ZERO, decode, encode
from partial_state_storage import Stored, decode as decode_state


def test_all_finite_fp16_magnitudes_have_a_valid_decoded_envelope():
    # Exhaust every finite magnitude, including subnormals and both signs.
    for sign in (0, 0x8000):
        for start in range(0, 0x7C00, 128):
            words = (np.arange(start, start + 128, dtype=np.uint16) | sign)[None]
            for scale in (-100, 0, 100):
                stored = Stored(
                    "scaled-fp16", words.view(np.float16), np.array([scale], np.int16)
                )
                bound = decode(encode(stored))
                assert np.all(np.abs(decode_state(stored)) <= bound[:, None])


def test_signed_zero_subnormal_and_power_boundary():
    half = np.zeros((3, 128), np.float16)
    half[0, 0] = -0.0
    half[1, 0] = np.nextafter(np.float16(0), np.float16(1))
    half[2, 0] = 1
    result = encode(Stored("scaled-fp16", half, np.zeros(3, np.int16)))
    np.testing.assert_array_equal(result, np.array([ZERO, -14, 1], np.int16))
    np.testing.assert_array_equal(decode(result), np.array([0, 2**-14, 2], np.float32))


def test_nonfinite_payload_and_reconstruction_overflow_are_explicit():
    half = np.full((1, 128), np.inf, np.float16)
    with pytest.raises(ValueError, match="nonfinite"):
        encode(Stored("scaled-fp16", half, np.zeros(1, np.int16)))
    with pytest.raises(OverflowError, match="not finite"):
        decode(np.array([128], np.int16))


def test_header_predictor_uses_metadata_without_decoded_state():
    kwargs = dict(
        source_steps=np.ones(1, np.float32),
        centers=np.zeros(1, np.int16),
        refined=np.zeros(1, bool),
        weight=prepare_weight_bound(
            np.ones((256, 128), np.int8), np.ones(128, np.float32)
        ),
    )
    header = predict(**kwargs, previous_bound=np.array([2], np.float32))
    assert header.bound[0] == 32770
    with pytest.raises(ValueError, match="without decoded"):
        predict(
            **kwargs,
            previous_bound=np.array([2], np.float32),
            previous=np.ones((1, 128), np.float32)
        )
