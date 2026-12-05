from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exact_dyadic_packing import (
    encode_float_exact,
    encode_float_groups,
    normalize_integer,
    trailing_zeros,
)


def test_trailing_zero_logic_includes_zero_and_all_uint32_positions():
    bits = np.array([0, *[1 << b for b in range(32)], 0xFFFFFFFF], np.uint32)
    np.testing.assert_array_equal(trailing_zeros(bits), [0, *range(32), 0])


def test_normalized_integer_grid_and_float_codec_are_identical_with_k_tails():
    rng = np.random.default_rng(42)
    codes = rng.integers(-127, 128, (2, 3, 512), dtype=np.int32)
    codes[:, :, :256] *= 32
    codes[:, :, 256:] *= 8
    codes[0, 0] = 0
    exponents = np.array(
        [[[-10, -7], [-8, -5], [-5, 2]], [[-7, -1], [-3, 2], [0, 4]]], np.int32
    )
    actual, refs, stats = normalize_integer(codes, exponents)
    real = np.ldexp(
        codes.reshape(2, 3, 2, 256).astype(np.float32), exponents[:, :, :, None]
    ).reshape(codes.shape)
    expected, other_refs = encode_float_groups(real)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(refs, other_refs)
    assert stats["zero_rows"] == 2 and stats["rows_with_removed_common_bits"] == 10
    tail_codes, tail_refs = encode_float_groups(real[:, :, :257])
    np.testing.assert_array_equal(
        np.ldexp(tail_codes[:, :, :256].astype(np.float32), tail_refs[:, :, 0, None]),
        real[:, :, :256],
    )
    np.testing.assert_array_equal(
        np.ldexp(tail_codes[:, :, 256:].astype(np.float32), tail_refs[:, :, 1, None]),
        real[:, :, 256:257],
    )


def test_subnormal_values_and_negative_zero_have_explicit_numeric_semantics():
    tiny = np.nextafter(np.float32(0), np.float32(1))
    data = np.array([[tiny, -tiny, 0, -0.0], [0, -0.0, 0, 0]], np.float32)
    codes, exponents = encode_float_exact(data)
    np.testing.assert_array_equal(codes, [[1, -1, 0, 0], [0, 0, 0, 0]])
    np.testing.assert_array_equal(exponents, [-149, 0])


@pytest.mark.parametrize(
    "data",
    [[1, 2**-30], [1, np.nextafter(np.float32(1), np.float32(2))], [float("inf"), 0]],
)
def test_wide_or_nonfinite_exact_pack_is_not_silently_rounded(data):
    with pytest.raises(ValueError):
        encode_float_exact(np.array([data], np.float32))


def test_two_byte_limit_is_checked_beyond_bit_span_only():
    with pytest.raises(ValueError):
        encode_float_exact(np.array([[32767, 1]], np.float32))
