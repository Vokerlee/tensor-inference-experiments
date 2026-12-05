from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from one_sided_post_precision import (
    digit_product,
    encode_limit,
    full_signed_dot,
    split256,
)
from winograd_precision_control import encode


def test_complete_supported_wide_domain_and_minus128_low_digits():
    values = np.arange(-32639, 32640, dtype=np.int32)
    low, high = split256(values)
    np.testing.assert_array_equal(
        low.astype(np.int32) + 256 * high.astype(np.int32), values
    )
    assert low.min() == -128 and high.max() == 127 and high.min() == -127
    with pytest.raises(ValueError):
        split256(np.array([32767], np.int32))


def test_full_signed_dot_handles_extreme_negative128_and_k256():
    lhs = np.full((2, 256), -128, np.int8)
    rhs = np.full((256, 128), -128, np.int8)
    np.testing.assert_array_equal(
        full_signed_dot(lhs, rhs), np.full((2, 128), 4194304, np.int32)
    )


@pytest.mark.parametrize("limits", [(8191, 127), (32639, 127), (127, 32639)])
def test_executed_one_sided_digit_dots_match_int64_with_n_tail(limits):
    rng = np.random.default_rng(sum(limits))
    lhs = rng.integers(-limits[0], limits[0] + 1, (2, 4, 256), dtype=np.int32)
    rhs = rng.integers(-limits[1], limits[1] + 1, (2, 256, 131), dtype=np.int32)
    lhs[:, 0] = 0
    rhs[:, :, 0] = 0
    actual, work = digit_product(lhs, rhs, limits)
    np.testing.assert_array_equal(actual, lhs.astype(np.int64) @ rhs.astype(np.int64))
    assert work["digit_pair_vectors"][1][1] == 0
    assert work["integer_group_values_checked"] == actual.size


def test_original_containing_w8_quantizer_is_unchanged():
    x = np.random.default_rng(42).normal(size=(3, 17)).astype(np.float32)
    actual, expected = encode_limit(x, 127), encode(x, 8)
    np.testing.assert_array_equal(actual.codes, expected.codes)
    np.testing.assert_array_equal(actual.steps, expected.steps)


def test_two_wide_operands_are_rejected_before_int32_reconstruction():
    with pytest.raises(ValueError):
        digit_product(
            np.ones((1, 1, 1), np.int32), np.ones((1, 1, 1), np.int32), (32639, 32639)
        )
