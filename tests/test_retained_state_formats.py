"""Packed-state numerical contracts, boundary cases and physical payloads."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from retained_state_formats import FORMATS, decode, encode, error_energy


def test_integer_rne_ties_and_minimal_containing_power():
    values = np.array([[32768, 3, 5, 7, -3, -5, -7, 0]], np.float32)
    state = encode(values)
    assert state.exponents.tolist() == [[1]]
    np.testing.assert_array_equal(decode(state), [[32768, 4, 4, 8, -4, -4, -8, 0]])
    boundary = encode(np.array([[32767, -32767]], np.float32))
    assert boundary.exponents.item() == 0
    assert boundary.codes[0, 0, :2].tolist() == [32767, -32767]


def test_fp16_and_bf16_ties_have_even_least_significant_bits():
    half = np.array([[1.00048828125, 1.00146484375, -1.00048828125]], np.float32)
    np.testing.assert_array_equal(decode(encode(half, "fp16")), [[1, 1.001953125, -1]])
    brain = np.array([[1.00390625, 1.01171875, -1.00390625]], np.float32)
    np.testing.assert_array_equal(decode(encode(brain, "bf16")), [[1, 1.015625, -1]])


@pytest.mark.parametrize("format", FORMATS)
def test_shapes_tail_padding_empty_batches_and_error_energy(format):
    values = np.random.default_rng(7468).normal(size=(2, 3, 131)).astype(np.float32)
    state = encode(values, format)
    restored = decode(state)
    assert restored.dtype == np.float32 and restored.shape == values.shape
    assert state.codes.shape == (2, 3, 2, 128)
    assert not state.codes[..., 1, 3:].any()
    expected = ((restored.astype(np.float64) - values.astype(np.float64)) ** 2).sum()
    assert np.isclose(error_energy(values, state).sum(), expected, rtol=2e-15)
    empty = encode(np.empty((0, 3, 129), np.float32), format)
    assert decode(empty).shape == (0, 3, 129)
    assert empty.payload_bytes == 0


def test_fp32_is_byte_exact_and_integer_zero_sign_is_explicit():
    values = np.array([[0, -0.0, 2**-149, -(2**-149)]], np.float32)
    assert decode(encode(values, "fp32")).tobytes() == values.tobytes()
    zero = decode(encode(values[:, :2], "scaled-int16"))
    assert not np.signbit(zero).any()


@pytest.mark.parametrize("bits", [8, 12, 16])
def test_subnormal_integer_ranges_and_half_scale_absolute_error(bits):
    values = np.array([1, 2, 3, 4, 0x7FFFFF], np.uint32).view(np.float32)[None]
    state = encode(values, f"scaled-int{bits}")
    restored = decode(state)
    step = np.ldexp(1.0, int(state.exponents.item()))
    assert np.max(np.abs(restored.astype(np.float64) - values)) <= step / 2
    limit = (1 << (bits - 1)) - 1
    assert np.max(np.abs(values.astype(np.float64))) <= limit * step
    assert np.max(np.abs(values.astype(np.float64))) > limit * step / 2


def test_payload_counts_int12_containers_and_narrow_output_padding():
    values = np.ones((1, 128), np.float32)
    for format in ("scaled-int12", "scaled-int16"):
        state = encode(values, format)
        assert state.payload_bytes == 258
        assert state.source_bytes == 512
    narrow = encode(values[:, :48])
    assert narrow.payload_bytes == 258 > narrow.source_bytes == 192


@pytest.mark.parametrize("format", FORMATS)
def test_nonfinite_input_is_rejected(format):
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="finite"):
            encode(np.array([[bad]], np.float32), format)


@pytest.mark.parametrize(
    "format",
    ["fp16", "bf16", "scaled-fp16", "scaled-int8", "scaled-int12", "scaled-int16"],
)
def test_finite_input_does_not_hide_reconstruction_overflow(format):
    with pytest.raises(ValueError, match="nonfinite"):
        encode(np.array([[np.finfo(np.float32).max]], np.float32), format)


def test_corrupt_storage_and_unsupported_contracts_are_rejected():
    values = np.ones((2, 129), np.float32)
    state = encode(values)
    bad_code = state.codes.copy()
    bad_code[0, 0, 0] = -32768
    for bad in (
        replace(state, codes=bad_code),
        replace(state, codes=state.codes.astype(np.float32)),
        replace(state, exponents=np.full_like(state.exponents, 32767)),
        replace(state, exponents=state.exponents.astype(np.int32)),
        replace(state, shape=(2, 1)),
        replace(state, group=True),
    ):
        with pytest.raises(ValueError):
            decode(bad)
    for bad in (
        values.astype(np.float64),
        np.array(1, np.float32),
        np.empty((1, 0), np.float32),
    ):
        with pytest.raises(ValueError):
            encode(bad)
    for group in (0, 127, True):
        with pytest.raises(ValueError):
            encode(values, group=group)
