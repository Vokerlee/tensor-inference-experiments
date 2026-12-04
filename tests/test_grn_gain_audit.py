"""Independent integer-dot replay against literal signed int64 arithmetic."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_grn_gain_placement import integer_product, prepare
from grn_gain_placement import weight


@pytest.mark.parametrize("rows", (0, 1, 7))
def test_replay_exact_dots_and_ordered_float32_rescaling(rows):
    rng = np.random.default_rng(20261204)
    codes = rng.integers(-128, 128, (rows, 3, 256), dtype=np.int16).astype(np.int8)
    weights = rng.integers(-128, 128, (5, 3, 256), dtype=np.int16).astype(np.int8)
    if rows:
        codes[0, 0] = -128
    weights[0, 0] = -128
    exponents = rng.integers(-8, 1, (rows, 3), dtype=np.int16)
    steps = rng.uniform(0.001, 0.1, (5, 3)).astype(np.float32)
    expected = np.zeros((rows, 5), np.float32)
    for group in range(3):
        dot = codes[:, group].astype(np.int64) @ weights[:, group].astype(np.int64).T
        expected += np.ldexp(
            dot.astype(np.float32) * steps[:, group], exponents[:, group, None]
        )
    actual = integer_product(codes, exponents, weights, steps)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def test_independent_upward_weight_steps_zero_group_and_k257_tail():
    x = np.zeros((3, 257), np.float32)
    x[0, 0], x[1, 256], x[2, 0] = 1.0, -0.75, 0.33
    q, s, values = prepare(x)
    expected = weight(x)
    np.testing.assert_array_equal(q, expected.codes)
    np.testing.assert_array_equal(s.view(np.uint32), expected.steps.view(np.uint32))
    np.testing.assert_array_equal(
        values.view(np.uint32), expected.values.view(np.uint32)
    )
    assert np.all(q[:, 1, 1:] == 0)
    assert s[0, 1] == 1 and s[1, 0] == 1
