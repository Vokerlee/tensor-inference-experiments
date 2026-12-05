from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from block_scale_formats import encode as legacy_encode
from block_scale_formats import multiply, prepare
from winograd_error_observer import restore_products
from winograd_precision_control import coefficients, digit_product, encode, evaluate


@pytest.mark.parametrize("bits", [8, 9, 10])
def test_codes_contain_current_maximum_and_zero_rows(bits):
    values = np.array([[0, 0, 0], [1, -3, 0.123], [1000, -0.5, 37]], np.float32)
    result = encode(values, bits)
    limit = 2 ** (bits - 1) - 1
    assert result.steps[0] == 1
    assert not result.codes[0].any()
    assert np.abs(result.codes).max() <= limit
    assert np.all(result.steps.astype(np.float64) * limit >= np.abs(values).max(-1))


def test_eight_bit_encoding_matches_established_linear_contract():
    values = np.random.default_rng(42).standard_normal((16, 8, 256)).astype(np.float32)
    codes, steps = legacy_encode(torch.from_numpy(values), "linear")
    current = encode(values, 8)
    assert np.array_equal(current.codes, codes.numpy())
    assert np.array_equal(current.steps, steps.numpy())


@pytest.mark.parametrize("value", [np.nan, np.inf, np.float32(1e-40)])
def test_unsupported_values_fail_without_silent_clipping(value):
    with pytest.raises(ValueError):
        encode(np.array([[value]], np.float32), 8)


def test_exact_wide_digits_charge_zero_aware_partial_output_panels():
    lhs = np.array([[[511, -255, 0], [0, 0, 0], [1, 0, 0]]], np.int32)
    rhs = np.zeros((1, 3, 130), np.int32)
    rhs[0, :, 0] = [511, -255, 3]
    rhs[0, :, 128] = [1, 0, 0]
    output, work = digit_product(lhs, rhs)
    assert np.array_equal(output, lhs.astype(np.int64) @ rhs.astype(np.int64))
    assert work["digit_pair_vectors"] == [[4, 2], [2, 1]]
    assert work["issued_vectors"] == 9
    assert work["dense_one_digit_vectors"] == 6
    assert work["prepared_digit_bank_bytes"] == 3 * 256 * 128
    assert not output[0, 1].any()


def test_extreme_ten_bit_dot_stays_exact_above_fp32_integer_range():
    lhs = np.full((1, 2, 256), 511, np.int32)
    rhs = np.full((1, 256, 1), -511, np.int32)
    output, _ = digit_product(lhs, rhs)
    assert output.dtype == np.int32
    assert np.all(output == -(511**2) * 256)


def test_complete_eight_bit_output_matches_historical_scale_inverse_and_bias():
    rng = np.random.default_rng(7)
    # BF16-derived inputs preserve the historical numerical domain.
    patches = torch.from_numpy(rng.standard_normal((2, 257, 6, 6)).astype(np.float32))
    weights = torch.from_numpy(rng.standard_normal((5, 257, 3, 3)).astype(np.float32))
    patches = patches.bfloat16().float()
    weights = weights.bfloat16().float()
    bias = np.array([0.25, -0.5, 0, 1, -1], np.float32)
    source, kernel = coefficients(patches.numpy(), weights.numpy())
    prepared = prepare(torch.from_numpy(kernel), "linear")
    products, _ = multiply(torch.from_numpy(source), prepared, "linear")
    expected = restore_products(products, 2).numpy() + bias[None, :, None, None]
    arrays, groups = evaluate(source, kernel, bias, activation_bits=8, weight_bits=8)
    assert np.array_equal(arrays["output"], expected)
    assert len(groups) == 2
    assert arrays["source_steps"].shape == (2, 16, 8)


def test_unequal_plane_counts_are_rejected():
    with pytest.raises(ValueError):
        evaluate(
            np.ones((16, 4, 2), np.float32),
            np.ones((15, 2, 3), np.float32),
            None,
            activation_bits=8,
            weight_bits=8,
        )
