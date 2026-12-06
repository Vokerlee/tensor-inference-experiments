"""Batched dots must retain exact integers, row masks and ordered FP32 scales."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from producer_batch_dots import products


@pytest.mark.parametrize("channels,outputs", ((1, 1), (32, 7), (128, 128), (256, 128)))
def test_actual_integer_dots_match_independent_int64_and_row_work(
    monkeypatch, channels, outputs
):
    rng = np.random.default_rng(channels)
    codes = rng.integers(-32639, 32640, (13, channels), dtype=np.int32)
    codes[0] = 0
    codes[1] = 128  # Boundary requiring both balanced digits.
    codes[2] = 256  # Exactly high only.
    codes[3] = 3  # Exactly low only.
    weights = rng.integers(-127, 128, (outputs, channels), dtype=np.int32)
    exponents = rng.integers(-8, 8, 13, dtype=np.int32)
    scales = rng.uniform(0.0001, 0.01, outputs).astype(np.float32)
    calls = []
    original = torch._int_mm

    def checked(lhs, rhs):
        value = original(lhs, rhs)
        np.testing.assert_array_equal(
            value.numpy(), lhs.numpy().astype(np.int64) @ rhs.numpy().astype(np.int64)
        )
        calls.append(len(lhs))
        return value

    monkeypatch.setattr(torch, "_int_mm", checked)
    actual = products(codes, exponents, weights, scales)
    expected = codes.astype(np.int64) @ weights.T.astype(np.int64)
    np.testing.assert_array_equal(actual.integer, expected)
    expected = expected.astype(np.float32)
    np.ldexp(expected, exponents[:, None], out=expected)
    np.multiply(expected, scales[None], out=expected)
    np.testing.assert_array_equal(
        actual.retired.view(np.uint32), expected.view(np.uint32)
    )
    assert actual.presence[:4].tolist() == [0, 3, 2, 1]
    assert sum(calls) == actual.work["issued_vectors"]
    assert len(calls) == actual.work["software_integer_matmul_calls"] <= 2
    assert actual.work["zero_coordinate_rows"] == 1


@pytest.mark.parametrize("zero_weight", (False, True))
def test_no_products_for_zero_source_or_weight(monkeypatch, zero_weight):
    codes = np.full((7, 32), 257 if zero_weight else 0, np.int32)
    weights = np.full((3, 32), 0 if zero_weight else 1, np.int32)

    def forbidden(*args):
        raise AssertionError("zero context executed a product")

    monkeypatch.setattr(torch, "_int_mm", forbidden)
    actual = products(codes, np.zeros(7, np.int32), weights, np.ones(3, np.float32))
    assert (
        actual.work["issued_vectors"]
        == actual.work["software_integer_matmul_calls"]
        == 0
    )
    assert not actual.integer.any() and not actual.retired.any()


def test_scale_order_keeps_integer_cancellation():
    codes = np.array([[32639, -32638]], np.int32)
    weights = np.array([[127, 127]], np.int32)
    actual = products(
        codes, np.array([0], np.int32), weights, np.array([0.00317], np.float32)
    )
    assert actual.retired[0, 0] == np.float32(127) * np.float32(0.00317)


@pytest.mark.parametrize("invalid", ("source", "weight", "scale"))
def test_invalid_domains_reject(invalid):
    codes = np.ones((1, 1), np.int32)
    weights = codes.copy()
    scales = np.ones(1, np.float32)
    if invalid == "source":
        codes[0, 0] = 32640
    elif invalid == "weight":
        weights[0, 0] = -128
    else:
        scales[0] = np.inf
    with pytest.raises(ValueError):
        products(codes, np.zeros(1, np.int32), weights, scales)
