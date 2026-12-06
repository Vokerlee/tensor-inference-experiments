from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from producer_grid import quantize
from producer_online_receiver import replay
from producer_stripe_receiver import replay as old_replay


@pytest.mark.parametrize("channels,outputs", [(1, 1), (32, 7), (257, 129)])
def test_composition_matches_old_products_inverse_and_has_no_extra_matmul(
    monkeypatch, channels, outputs
):
    rng = np.random.default_rng(channels)
    source = rng.normal(size=(1, channels, 6, 6)).astype(np.float32)
    weight = rng.normal(size=(outputs, channels, 3, 3)).astype(np.float32)
    bias = rng.normal(size=outputs).astype(np.float32)
    expected = old_replay(source, weight, bias)
    grid = quantize(torch.from_numpy(source), group=128, spatial=1, bits=8)
    original = torch._int_mm
    calls = []

    def checked(left, right):
        result = original(left, right)
        independent = left.numpy().astype(np.int64) @ right.numpy().astype(np.int64)
        np.testing.assert_array_equal(result.numpy(), independent)
        calls.append(1)
        return result

    monkeypatch.setattr(torch, "_int_mm", checked)
    actual = replay(grid, weight, bias)
    np.testing.assert_array_equal(
        actual.output.view(np.uint32),
        expected.outputs["column-scatter"].view(np.uint32),
    )
    assert (
        len(calls)
        == actual.work["integer_product_calls"]
        == actual.work["issued_vectors"]
        == expected.work["issued_vectors"]
    )
    old = {
        (p["plane"], p["channel_start"], p["output_start"]): p
        for p in expected.partials
    }
    for row in actual.partials:
        baseline = old[row["plane"], row["channel_start"], row["output_start"]]
        for key in ("integer_output", "retired_output", "weight_codes", "weight_steps"):
            assert row[key] == baseline[key]
    for row in actual.panels:
        assert row["six_plane_result_bytes"] == 6 * 4 * row["outputs"] * row["windows"]
        assert row["paired_partial_bytes"] == 4 * row["outputs"] <= 512
        assert row["source_common_header_bytes"] == 2 * row["windows"]
        assert row["transform_scratch_bytes"] <= 1024
        assert row["digit_buffer_bytes"] <= 512
        assert row["padded_retired_interface_vector_bytes"] == 512


@pytest.mark.parametrize("zero_weight", [False, True])
def test_zero_rows_or_zero_weight_context_do_not_execute_products(
    monkeypatch, zero_weight
):
    source = torch.ones((1, 32, 6, 6)) if zero_weight else torch.zeros((1, 32, 6, 6))
    weight = (
        np.zeros((3, 32, 3, 3), np.float32)
        if zero_weight
        else np.ones((3, 32, 3, 3), np.float32)
    )

    def forbidden(*args):
        raise AssertionError("a zero context emitted an unnecessary matrix product")

    monkeypatch.setattr(torch, "_int_mm", forbidden)
    result = replay(quantize(source, group=128, spatial=1, bits=8), weight)
    assert result.work["issued_vectors"] == 0
    np.testing.assert_array_equal(result.output, 0)


@pytest.mark.parametrize("channels,outputs", [(1, 1), (32, 7), (257, 129)])
def test_retained_columns_preserve_all_products_and_outputs_with_charged_cache(
    channels, outputs
):
    from producer_column_stream import ColumnRows

    rng = np.random.default_rng(channels)
    source = torch.from_numpy(rng.normal(size=(1, channels, 6, 6)).astype(np.float32))
    weight = rng.normal(size=(outputs, channels, 3, 3)).astype(np.float32)
    grid = quantize(source, group=128, spatial=1, bits=8)
    plain = replay(grid, weight)
    column = replay(grid, weight, row_provider_factory=ColumnRows)
    np.testing.assert_array_equal(
        column.output.view(np.uint32), plain.output.view(np.uint32)
    )
    assert column.partials == plain.partials
    for key, value in plain.work.items():
        expected = (
            value // 2
            if key == "alignment_source_value_reads"
            else (value // 3 * 2 if key == "transform_scalar_additions" else value)
        )
        assert column.work[key] == expected
    assert (
        column.work["column_i16_reads"]
        == plain.work["alignment_source_value_reads"] // 2
    )
    for panel, old in zip(column.panels, plain.panels, strict=True):
        assert panel["producer_column_cache_bytes"] == 8 * panel["windows"] * min(
            channels, 256
        )
        for key, value in old.items():
            assert panel[key] == (
                value // 2 if key == "transform_scratch_bytes" else value
            )
