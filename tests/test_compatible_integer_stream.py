from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compatible_integer_stream import CompatibleIntegerStream, result_reservation


def inverse(products):
    a = np.array([[1, 1, 1, 0], [0, 1, -1, -1]], np.int64)
    return a @ products.astype(np.int64) @ a.T


@pytest.mark.parametrize("groups,windows,outputs", [(1, 1, 1), (3, 5, 7), (2, 2, 128)])
def test_current_k_integer_inverse_then_scaling_matches_independent_matrix_graph(
    groups, windows, outputs
):
    rng = np.random.default_rng(outputs)
    stream = CompatibleIntegerStream(groups=groups, windows=windows, outputs=outputs)
    expected = None
    for k in range(groups):
        products = rng.integers(-100000, 100000, (windows, outputs, 4, 4), np.int32)
        exponents = rng.integers(-20, 6, windows, np.int16)
        steps = rng.uniform(0.001, 0.1, outputs).astype(np.float32)
        current = np.ldexp(
            inverse(products).astype(np.float32), exponents[:, None, None, None]
        )
        current *= steps[None, :, None, None]
        expected = current if expected is None else expected + current
        stream.begin_group(k, exponents, steps)
        for j in range(4):
            for i in range(4):
                for m in range(windows):
                    stream.push(k, j, i, m, products[m, :, i, j])
    np.testing.assert_array_equal(
        stream.finish().view(np.uint32), expected.view(np.uint32)
    )
    assert stream.integer_additions == 24 * groups * windows * outputs
    assert stream.fp32_additions == 4 * (groups - 1) * windows * outputs
    assert stream.converted_values == 4 * groups * windows * outputs
    state = stream.state
    assert state["integer_partial_bytes"] == 6 * windows * outputs * 4
    assert state["fp32_ordered_sum_bytes"] == 4 * windows * outputs * 4
    assert stream.integer.dtype == stream.vertical.dtype == np.int32
    assert stream.output.dtype == np.float32


def test_scaling_coordinates_early_changes_the_selected_integer_operator_rounding():
    # All unscaled prefixes below 2**24: conversion itself is exact here.
    products = np.zeros((1, 1, 4, 4), np.int32)
    products[0, 0, :3, 0] = [1000001, -1000000, 1]
    step = np.float32(0.0031415927)
    correct = inverse(products).astype(np.float32) * step
    early = products.astype(np.float32) * step
    # Explicit FP32 order, not an algebraically simplified expression.
    wrong = (early[0, 0, 0, 0] + early[0, 0, 1, 0]) + early[0, 0, 2, 0]
    assert correct[0, 0, 0, 0].view(np.uint32) != wrong.view(np.uint32)


def test_order_alias_overflow_and_incomplete_groups_are_rejected():
    stream = CompatibleIntegerStream(groups=2, windows=1, outputs=1)
    exponents, steps = np.zeros(1, np.int16), np.ones(1, np.float32)
    with pytest.raises(ValueError):
        stream.push(0, 0, 0, 0, np.zeros(1, np.int32))
    stream.begin_group(0, exponents, steps)
    with pytest.raises(ValueError):
        stream.begin_group(1, exponents, steps)
    with pytest.raises(ValueError):
        stream.push(0, 0, 1, 0, np.zeros(1, np.int32))
    with pytest.raises(ValueError):
        stream.push(0, 0, 0, 0, stream.vertical[0, 0])
    stream.push(0, 0, 0, 0, np.array([2**31 - 1], np.int32))
    with pytest.raises(OverflowError):
        stream.push(0, 0, 1, 0, np.ones(1, np.int32))
    with pytest.raises(ValueError):
        stream.finish()


def test_four_byte_collector_does_not_inherit_the_raw_six_plane_budget():
    row = result_reservation(256)
    assert row["raw_scaled_six_plane_result_bytes"] == 791040
    assert row["vector_provider_result_bytes"] == 1315328
    assert row["matrix_oracle_result_bytes"] == 1446400
    assert row["current_scale_bytes"] == 1024
    # Result-only capacity, not a valid complete pipeline cohort by itself.
    capacity = 2 * 1024**2
    limits = {}
    for key in ("vector_provider_result_bytes", "raw_scaled_six_plane_result_bytes"):
        limits[key] = max(
            m for m in range(1, 1024) if result_reservation(m)[key] <= capacity
        )
    assert limits == dict(
        vector_provider_result_bytes=408, raw_scaled_six_plane_result_bytes=681
    )
