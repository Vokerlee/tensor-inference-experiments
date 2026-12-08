"""First-write admission, signed zeros and paid work against independent RNE."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coordinate_state import CoordinateState


@pytest.mark.parametrize(
    "format,dtype",
    [("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)],
)
@pytest.mark.parametrize("regions,outputs", [(1, 1), (7, 17), (92, 128)])
def test_first_write_preserves_full_recurrence_and_charges_metadata(
    format, dtype, regions, outputs
):
    planes, groups = 3, 4
    state = CoordinateState(
        planes, regions, outputs, format, initialization="first-write"
    )
    explicit = CoordinateState(planes, regions, outputs, format)
    expected = torch.zeros((planes, regions, outputs), dtype=dtype)
    # Poison allocation contents: reading or depending on them is a defect.
    state.words.fill(0xFFFF if format == "bf16" else np.nan)
    rng = np.random.default_rng(814)
    for _ in range(groups):
        for plane in range(planes):
            value = rng.standard_normal((regions, outputs), dtype=np.float32)
            value.flat[::5] = np.float32(-0.0)
            state.add(plane, value)
            explicit.add(plane, value)
            expected[plane] = (expected[plane].float() + torch.from_numpy(value)).to(
                dtype
            )
    actual = state.materialize()
    np.testing.assert_array_equal(
        actual.view(np.uint32), explicit.materialize().view(np.uint32)
    )
    np.testing.assert_array_equal(
        actual.view(np.uint32), expected.float().numpy().view(np.uint32)
    )
    count = planes * regions * outputs
    width = 4 if format == "fp32" else 2
    assert state.work["coordinate_state_initialization_bytes"] == 0
    assert state.work["coordinate_state_read_bytes"] == groups * count * width
    assert state.work["coordinate_state_write_bytes"] == groups * count * width
    assert state.work["coordinate_state_to_fp32_values"] == groups * count * (
        format != "fp32"
    )
    assert state.work["coordinate_first_write_values"] == count
    assert state.work["coordinate_zero_test_values"] == count
    assert state.work["coordinate_zero_select_values"] == count
    assert state.work["coordinate_state_add_values"] == (groups - 1) * count
    assert state.work["coordinate_metadata_initialization_bytes"] == planes
    assert state.work["coordinate_metadata_write_bytes"] == planes
    assert state.owned_bytes == explicit.owned_bytes + planes + regions * outputs


@pytest.mark.parametrize(
    "format,dtype",
    [("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)],
)
def test_zero_is_canonicalized_before_rounding_not_after(format, dtype):
    # Includes FP32 -0 produced by two nonzero scale factors, and negative
    # nonzero values which must round to typed -0 only at the subsequent store.
    tiny = np.nextafter(np.float32(0), np.float32(1))
    with np.errstate(under="ignore"):
        scaled = np.float32(-tiny) * np.float32(0.25)
    assert scaled.view(np.uint32) == 0x80000000
    value = np.asarray([[-0.0, 0.0, -tiny, tiny, -1e-12, 1e-12, scaled]], np.float32)
    state = CoordinateState(1, 1, 7, format, initialization="first-write")
    state.add(0, value)
    expected = (torch.zeros((1, 7)) + torch.from_numpy(value)).to(dtype).float()
    bits = state.materialize()[0].view(np.uint32)
    np.testing.assert_array_equal(bits, expected.numpy().view(np.uint32))
    assert bits[0, 0] == bits[0, 6] == 0
    if format != "fp32":
        assert bits[0, 2] == 0x80000000


@pytest.mark.parametrize("format", ["fp32", "fp16", "bf16"])
def test_unwritten_plane_and_row_cannot_expose_uninitialized_backing(format):
    state = CoordinateState(2, 2, 7, format, initialization="first-write")
    for plane in (0, 1):
        with pytest.raises(ValueError, match="first contribution"):
            state.load(plane, np.empty((2, 7), np.float32))
        with pytest.raises(ValueError, match="first contribution"):
            state.load_row(plane, 0, np.empty(7, np.float32))
    with pytest.raises(ValueError, match="first contribution"):
        state.materialize()
    state.add(0, np.ones((2, 7), np.float32))
    state.load_row(0, 1, np.empty(7, np.float32))
    with pytest.raises(ValueError, match="first contribution"):
        state.load_row(1, 0, np.empty(7, np.float32))


@pytest.mark.parametrize("format", ["fp16", "bf16"])
def test_failed_first_store_is_atomic_and_retry_remains_a_first_write(format):
    state = CoordinateState(1, 1, 7, format, initialization="first-write")
    state.words.fill(123)
    before = state.words.copy()
    before_work = state.work.copy()
    value = np.ones((1, 7), np.float32)
    value[0, -1] = 65520 if format == "fp16" else np.finfo(np.float32).max
    with pytest.raises(ValueError, match="store overflow"):
        state.add(0, value)
    np.testing.assert_array_equal(state.words, before)
    assert state.work == before_work and state.unwritten[0]
    state.add(0, np.ones((1, 7), np.float32))
    assert not state.unwritten[0] and state.work["coordinate_first_write_values"] == 7


@pytest.mark.parametrize("plane", [-1, 2, True, 0.5])
def test_invalid_first_write_plane_rejects_without_touching_data(plane):
    state = CoordinateState(2, 1, 7, "fp16", initialization="first-write")
    before = state.work.copy()
    with pytest.raises(ValueError):
        state.add(plane, np.ones((1, 7), np.float32))
    assert state.work == before and np.all(state.unwritten)
