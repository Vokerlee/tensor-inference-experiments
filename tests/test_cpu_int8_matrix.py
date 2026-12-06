"""Independent integer dots, declared scale order, tails and underflow guards."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cpu_int8_matrix import linear, linear_steps, prepare_weights


def test_nonbinary_source_steps_match_independent_int64_products_and_scale_order():
    torch.set_num_threads(2)
    rng = np.random.default_rng(59)
    a = rng.integers(-15, 16, (3, 2, 256), dtype=np.int16).astype(np.int8)
    b = rng.integers(-127, 128, (5, 2, 256), dtype=np.int16).astype(np.int8)
    ws = rng.uniform(0.001, 0.01, (5, 2)).astype(np.float32)
    source = rng.uniform(0.003, 0.03, (3, 2)).astype(np.float32)
    weights = prepare_weights(b, ws)
    expected = np.zeros((3, 5), np.float32)
    for g in range(2):
        dot = a[:, g].astype(np.int64) @ b[:, g].astype(np.int64).T
        expected += (dot.astype(np.float32) * ws[:, g]) * source[:, g, None]
    np.testing.assert_array_equal(linear_steps(a, source, weights).numpy(), expected)
    powers = np.array([[-8, -7], [-6, -5], [-4, -3]], np.int16)
    np.testing.assert_array_equal(
        linear_steps(a, np.ldexp(np.ones((3, 2), np.float32), powers), weights).numpy(),
        linear(a, powers, weights).numpy(),
    )


def test_cpu_signed_extremes_and_ordered_group_reference():
    torch.set_num_threads(2)
    rng = np.random.default_rng(20261204)
    a = rng.integers(-128, 128, (3, 2, 256), dtype=np.int16).astype(np.int8)
    b = rng.integers(-128, 128, (5, 2, 256), dtype=np.int16).astype(np.int8)
    a[0, 0] = -128
    b[0, 0] = -128
    steps = rng.uniform(0.001, 0.01, (5, 2)).astype(np.float32)
    exponents = np.array([[-8, -7], [-2, -3], [0, -1]], np.int16)
    decrement = np.array([2, 1, 2], np.int16)
    weights = prepare_weights(b, steps)
    expected = np.zeros((3, 5), np.float32)
    for g in range(2):
        dot = a[:, g].astype(np.int64) @ b[:, g].astype(np.int64).T
        weighted = dot.astype(np.float32) * steps[:, g]
        expected += np.ldexp(weighted, exponents[:, g, None] - decrement[:, None])
    actual = linear(a, exponents, weights, row_decrement=decrement).numpy()
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    assert weights.matrices[0].shape == (256, 128)


def test_zero_rows_do_not_need_a_matrix_call_and_tail_shape_is_preserved():
    weights = prepare_weights(
        np.ones((3, 1, 256), np.int8), np.ones((3, 1), np.float32)
    )
    result = linear(np.empty((0, 1, 256), np.int8), np.empty((0, 1), np.int16), weights)
    assert result.shape == (0, 3)


def test_normalization_underflow_rejects_both_subnormals_and_zero_loss():
    a = np.zeros((1, 1, 256), np.int8)
    a[0, 0, 0] = 1
    b = np.zeros((1, 1, 256), np.int8)
    b[0, 0, 0] = 1
    weights = prepare_weights(b, np.array([[np.finfo(np.float32).tiny]], np.float32))
    with pytest.raises(ValueError, match="subnormal"):
        linear(
            a,
            np.zeros((1, 1), np.int16),
            weights,
            row_decrement=np.array([1], np.int16),
        )
    weights = prepare_weights(b, np.ones((1, 1), np.float32))
    with pytest.raises(ValueError, match="underflow"):
        linear(a, np.array([[-150]], np.int16), weights)
