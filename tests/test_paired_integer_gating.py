"""Skipping observer groups must preserve states, including all-zero inputs."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paired_integer_gating as gated
from block_scale_formats import encode_fractional
from paired_integer_observer import FORMATS, predict, prepare
from test_paired_integer_observer import fixture


@pytest.mark.parametrize("format", FORMATS)
@pytest.mark.parametrize("mask", ["empty", "mixed", "full"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_compacted_states_and_energy_are_bit_identical(format, mask, dtype):
    geometry, q, e, scales = fixture()
    flags = torch.full(q.shape[:-1], mask != "empty", dtype=torch.bool)
    if mask == "mixed":
        flags[0, 0, 0] = False
        flags[1, :, 1] = False
    q[~flags] = 0
    e[~flags] = 0
    packed = prepare(geometry, format)
    expected = predict(q, scales, e, packed, dtype=dtype)
    actual = gated.predict(q, scales, e, packed, flags, dtype=dtype)
    for key in (
        "energy",
        "projection_accumulator",
        "residual_accumulator",
        "first_components",
        "second_components",
    ):
        assert torch.equal(getattr(actual, key), getattr(expected, key)), key
    cells = int(flags.sum()) * 256
    assert actual.work["integer_component_squares"] == 2 * cells
    assert actual.work["integer_additions_before_reductions"] == 4 * cells
    assert actual.work["observer_skipped_zero_groups"] == int((~flags).sum())
    assert actual.work["source_fractional_residual_subtractions"] == q.numel()
    assert actual.work["observer_selected_index_bytes"] == int(flags.sum()) * 3 * 8


def test_zero_groups_are_removed_before_integer_arithmetic(monkeypatch):
    geometry, q, e, scales = fixture()
    flags = torch.zeros(q.shape[:-1], dtype=torch.bool)
    flags[0, 0, 0] = True
    q[~flags] = 0
    e[~flags] = 0
    original = gated.integer_groups
    shapes = []

    def checked(q, e, *args):
        shapes.append(tuple(q.shape))
        return original(q, e, *args)

    monkeypatch.setattr(gated, "integer_groups", checked)
    gated.predict(q, scales, e, prepare(geometry), flags)
    assert shapes == [(1, 256)]
    q[1, 0, 0, 0] = 1
    with pytest.raises(ValueError, match="skipped group"):
        gated.predict(q, scales, e, prepare(geometry), flags)
    with pytest.raises(ValueError, match="boolean"):
        gated.predict(q, scales, e, prepare(geometry), flags.float())


def test_quantizer_returns_source_zero_flag_without_changing_codes_or_residual():
    groups = torch.zeros(2, 3, 256)
    groups[0, 1, 7] = 1
    groups[1, 2, 11] = -1e-10
    expected = encode_fractional(groups, "linear")
    actual = encode_fractional(groups, "linear", return_nonzero=True)
    assert all(torch.equal(a, b) for a, b in zip(expected, actual[:3]))
    assert actual[3].tolist() == [[False, True, False], [False, False, True]]
