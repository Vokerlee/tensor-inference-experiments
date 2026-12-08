"""Independent dtype arithmetic, exceptional ranges and streamed inverse gates."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coordinate_state import CoordinateState
from coordinate_column_inverse import inverse
from quadratic_winograd import scheme


@pytest.mark.parametrize(
    "format,dtype",
    [("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)],
)
def test_fp32_add_then_typed_store_matches_independent_torch_rounding(format, dtype):
    rng = np.random.default_rng(42)
    state = CoordinateState(3, 2, 7, format)
    expected = torch.zeros((3, 2, 7), dtype=dtype)
    for _ in range(5):
        values = rng.standard_normal((3, 2, 7), dtype=np.float32)
        for p in range(3):
            state.add(p, values[p])
            expected[p] = (expected[p].float() + torch.from_numpy(values[p])).to(dtype)
    actual = state.materialize()
    np.testing.assert_array_equal(
        actual.view(np.uint32), expected.float().numpy().view(np.uint32)
    )
    assert state.words.nbytes == 3 * 2 * 7 * (4 if format == "fp32" else 2)
    assert state.work["coordinate_state_write_bytes"] == 5 * state.words.nbytes
    assert state.work["coordinate_state_read_bytes"] == 6 * state.words.nbytes
    assert (
        state.words.dtype == np.uint16
        if format == "bf16"
        else state.words.dtype == (np.float32 if format == "fp32" else np.float16)
    )


def test_fp16_midpoint_underflow_signed_zero_and_atomic_overflow():
    state = CoordinateState(1, 1, 7, "fp16")
    value = np.asarray(
        [[1.00048828125, 1.00146484375, 65519, -65519, 1e-12, -1e-12, -0.0]], np.float32
    )
    state.add(0, value)
    np.testing.assert_array_equal(
        state.materialize().view(np.uint32),
        torch.from_numpy(value + np.float32(0))
        .half()
        .float()
        .numpy()
        .view(np.uint32)[None],
    )
    before = state.words.copy()
    with pytest.raises(ValueError, match="FP16"):
        state.add(0, np.full((1, 7), 65520, np.float32))
    np.testing.assert_array_equal(state.words, before)


def test_bf16_exponent_limit_and_round_to_even_midpoints():
    state = CoordinateState(1, 1, 4, "bf16")
    value = np.asarray([[1.00390625, 1.01171875, 1e-40, -1e-40]], np.float32)
    state.add(0, value)
    np.testing.assert_array_equal(
        state.materialize().view(np.uint32),
        torch.from_numpy(value).bfloat16().float().numpy().view(np.uint32)[None],
    )
    before = state.words.copy()
    with pytest.raises(ValueError, match="BF16"):
        state.add(0, np.full((1, 4), np.finfo(np.float32).max, np.float32))
    np.testing.assert_array_equal(state.words, before)


@pytest.mark.parametrize("format", ["fp32", "fp16", "bf16"])
def test_column_inverse_uses_bounded_owned_buffers_and_exact_small_integer_identity(
    format,
):
    rng = np.random.default_rng(5)
    values = rng.integers(-16, 17, size=(49, 2, 7)).astype(np.float32)
    state = CoordinateState(49, 2, 7, format)
    for p in range(49):
        state.add(p, values[p])
    matrix = scheme("quadratic-f4").output.numpy()
    result, work = inverse(state, matrix)
    expected = np.einsum(
        "ip,pqmn,jq->mnij",
        matrix.astype(np.int64),
        values.reshape(7, 7, 2, 7).astype(np.int64),
        matrix.astype(np.int64),
    )
    np.testing.assert_array_equal(result, expected.astype(np.float32))
    assert work["peak_inverse_column_bytes"] == 7 * 2 * 7 * 4
    assert work["peak_inverse_vertical_bytes"] == 28 * 2 * 7 * 4
    assert (
        work["peak_internal_result_workspace_bytes"]
        == state.owned_bytes + (28 + 16) * 2 * 7 * 4
    )
    assert work["column_inverse_scalar_additions"] == 154 * 2 * 7
    assert state.work["coordinate_state_read_bytes"] == 2 * state.words.nbytes


def test_unsupported_inverse_and_nonfinite_update_reject():
    state = CoordinateState(49, 1, 1, "fp16")
    with pytest.raises(ValueError):
        state.add(0, np.full((1, 1), np.nan, np.float32))
    matrix = scheme("quadratic-f4").output.numpy()
    matrix[0, 0] = 0.5
    with pytest.raises(ValueError):
        inverse(state, matrix)
