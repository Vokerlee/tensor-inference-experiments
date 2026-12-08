"""Literal inverse word identity, recurrent typed state and bounded lifetime."""

from pathlib import Path
import sys
import weakref

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coordinate_state import CoordinateState
from ordered_column_inverse import COLUMNS, OrderedColumnInverse, column_planes
from packed_complex_inverse import inverse


@pytest.mark.parametrize("format", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("regions,outputs", [(1, 7), (17, 7), (53, 128)])
@pytest.mark.parametrize("rowwise", [False, True])
def test_recurrent_state_preserves_inverse_words_and_releases_columns(
    format, regions, outputs, rowwise
):
    rng = np.random.default_rng(regions + outputs)
    # Generate contributions once; each coordinate sees the same K order.
    updates = np.ldexp(
        rng.standard_normal((3, 36, regions, outputs), dtype=np.float32),
        rng.integers(-20, 10, (3, 36, regions, outputs)),
    )
    state = CoordinateState(36, regions, outputs, format)
    for group in updates:
        for plane, value in enumerate(group):
            state.add(plane, value)
    state.words[0, 0, 0] = np.uint16(0x8000) if format == "bf16" else -0.0
    expected, old_sizes = inverse(state)
    streamed = OrderedColumnInverse(regions, outputs, format, rowwise=rowwise)
    for column in COLUMNS:
        streamed.begin(column)
        planes = column_planes(column)
        for group in updates:
            for plane in planes:
                streamed.add(plane, group[plane])
        if 0 in planes:
            streamed.active.words[planes.index(0), 0, 0] = state.words[0, 0, 0]
        owned = streamed.active
        assert owned.words.shape[0] == (12 if column == 3 else 6)
        refs = [weakref.ref(value) for value in (owned, owned.words, owned.scratch)]
        if owned.rounding is not None:
            refs.append(weakref.ref(owned.rounding))
        del owned
        streamed.finish()
        assert all(ref() is None for ref in refs)
    actual, sizes = streamed.result()
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    assert streamed.work == {
        **state.work,
        **{
            key: value
            for key, value in old_sizes.items()
            if key.startswith("packed_inverse_scalar_")
        },
    }
    factor = {"fp32": 148, "fp16": 124, "bf16": 128}[format]
    expected_peak = factor * regions * outputs
    if rowwise:
        expected_peak -= 32 * (regions - 1) * outputs
    assert sizes["peak_internal_result_workspace_bytes"] == expected_peak
    assert sizes["peak_inverse_column_bytes"] == 0
    assert (
        sizes["peak_inverse_vertical_bytes"]
        == 32 * (1 if rowwise else regions) * outputs
    )
    assert sizes["peak_coordinate_accumulator_bytes"] == (
        12 * (4 if format == "fp32" else 2) * regions * outputs
    )


@pytest.mark.parametrize("rowwise", [False, True])
def test_all_real_coordinate_basis_vectors_and_schedule_guards(rowwise):
    # Each region is a different basis vector; no unconstrained complex input.
    state = CoordinateState(36, 36, 1, "fp32")
    for plane in range(36):
        state.words[plane, plane, 0] = 1
    expected, _ = inverse(state)
    streamed = OrderedColumnInverse(36, 1, "fp32", rowwise=rowwise)
    with pytest.raises(ValueError):
        streamed.result()
    with pytest.raises(ValueError):
        streamed.begin(1)
    with pytest.raises(ValueError):
        streamed.finish()
    for column in COLUMNS:
        streamed.begin(column)
        with pytest.raises(ValueError):
            streamed.begin(column)
        planes = column_planes(column)
        for plane in planes:
            streamed.add(plane, state.words[plane])
        other = next(plane for plane in range(36) if plane not in planes)
        with pytest.raises(ValueError):
            streamed.add(other, state.words[other])
        streamed.finish()
    np.testing.assert_array_equal(streamed.result()[0], expected)
    with pytest.raises(ValueError):
        streamed.begin(0)
    with pytest.raises(ValueError):
        column_planes(4)
    with pytest.raises(ValueError):
        OrderedColumnInverse(0, 1, "fp32")


def test_rowwise_inverse_never_loads_full_planes_or_allocates_a_wide_column(
    monkeypatch,
):
    rows, outputs = 17, 7
    inverse = OrderedColumnInverse(rows, outputs, "fp16", rowwise=True)
    original_empty, original_row_load = np.empty, CoordinateState.load_row
    shapes, reads = [], []

    def empty(shape, *args, **kwargs):
        shapes.append(shape)
        return original_empty(shape, *args, **kwargs)

    def row_load(state, plane, row, target):
        assert target.shape == (outputs,) and np.shares_memory(target, state.scratch)
        reads.append((plane, row))
        return original_row_load(state, plane, row, target)

    def full_load(*args):
        raise AssertionError("row-wise inverse loaded a full coordinate plane")

    monkeypatch.setattr(np, "empty", empty)
    monkeypatch.setattr(CoordinateState, "load_row", row_load)
    monkeypatch.setattr(CoordinateState, "load", full_load)
    for column in COLUMNS:
        inverse.begin(column)
        inverse.finish()
    assert len(reads) == 36 * rows
    assert shapes == [
        shape
        for components in (4, 4, 4, 8, 4)
        for shape in ((rows, outputs), (components, outputs))
    ]
