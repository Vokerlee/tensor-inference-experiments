"""Mixed execution covers each row/panel once and keeps batch RNG coordinates."""

from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as functional
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import projection_mixed_precision as runtime
from projection_risk_torch import encode, source_grid
from projection_scale_formats import encode_source


def operands(k=257, n=129):
    source = (torch.arange(4 * k).reshape(4, k).remainder(47).float() / 13).bfloat16()
    weight = torch.arange(n * k).reshape(n, k).remainder(5).sub(2).bfloat16()
    return (
        source,
        weight,
        SimpleNamespace(output_size=n, reduction_size=k, panel_width=128),
    )


def test_uniform_rne_preserves_input_and_exact_receiving_work_with_tails():
    source, weight, geometry = operands()
    before = source.clone()
    scale, _ = source_grid(source)
    quantized = encode(source, scale, rounding="rne")
    expected = functional.linear(quantized, weight)
    result, records = runtime.project(
        source,
        weight,
        None,
        geometry,
        None,
        None,
        mode="uniform-a8",
        rounding="rne",
        row_batch=2,
    )
    assert torch.equal(result, expected) and torch.equal(source, before)
    assert (
        sum(r["receiving_macs"] for r in records)
        == source.shape[0] * geometry.output_size * geometry.reduction_size
    )
    assert sum(r["generated_rng_values"] for r in records) == 0


@pytest.mark.parametrize("format", ["dyadic3", "linear"])
def test_uniform_general_scales_execute_one_product_cover_without_rng(format):
    source, weight, geometry = operands()
    before = source.clone()
    expected_source, scales, active = encode_source(source, format=format)
    expected = functional.linear(expected_source, weight)
    result, records = runtime.project(
        source,
        weight,
        None,
        geometry,
        None,
        None,
        mode="uniform-a8",
        rounding="rne",
        activation_scale_format=format,
        row_batch=2,
    )
    assert torch.equal(result, expected) and torch.equal(source, before)
    assert torch.equal(torch.cat([row["scales"] for row in records]), scales)
    assert torch.equal(torch.cat([row["active"] for row in records]), active)
    assert (
        sum(row["receiving_macs"] for row in records)
        == source.numel() * geometry.output_size
    )
    assert sum(row["generated_rng_values"] for row in records) == 0
    assert all(row["activation_scale_format"] == format for row in records)


@pytest.mark.parametrize(
    "mode,rounding",
    [("adaptive-a8", "sr16"), ("uniform-a8", "sr16"), ("panel-a16", "rne")],
)
def test_general_scale_control_cannot_inherit_the_pot_stochastic_policy(mode, rounding):
    source, weight, geometry = operands()
    with pytest.raises(ValueError, match="uniform nearest-even"):
        runtime.project(
            source,
            weight,
            None,
            geometry,
            None,
            None,
            mode=mode,
            rounding=rounding,
            activation_scale_format="linear",
        )


def test_mixed_panels_choose_disjoint_sources_and_never_repeat_full_work(monkeypatch):
    source, weight, geometry = operands()
    selected = torch.tensor(
        [[True, False], [False, True], [True, True], [False, False]]
    )
    scale, active = source_grid(source)
    monkeypatch.setattr(
        runtime,
        "observe",
        lambda *a: SimpleNamespace(
            scales=scale, active=active, accept=lambda t: selected
        ),
    )
    seed = lambda start: 487 + start
    quantized = encode(
        source, scale, generator=torch.Generator("cpu").manual_seed(seed(0))
    )
    result, records = runtime.project(
        source,
        weight,
        None,
        geometry,
        None,
        source,
        mode="adaptive-a8",
        row_batch=4,
        seed_for_batch=seed,
    )
    expected = torch.empty_like(result)
    for row in range(len(source)):
        for p, left in enumerate(range(0, 129, 128)):
            values = quantized if selected[row, p] else source
            expected[row : row + 1, left : left + 128] = functional.linear(
                values[row : row + 1], weight[left : left + 128]
            )
    assert torch.equal(result, expected)
    assert records[0]["receiving_macs"] == 4 * 257 * 129
    assert records[0]["receiving_products"] == 4
    assert records[0]["rows_with_any_low_panel"] == 3


def test_skipping_an_unused_batch_does_not_shift_later_random_stream(monkeypatch):
    source, weight, geometry = operands(k=3, n=2)
    scale, _ = source_grid(source)
    seed = lambda start: 7819 + start
    uniform, _ = runtime.project(
        source,
        weight,
        None,
        geometry,
        None,
        None,
        mode="uniform-a8",
        row_batch=2,
        seed_for_batch=seed,
    )
    calls = []

    def observe(values, *args):
        current_scale, current_active = source_grid(values)
        current = len(calls)
        calls.append(current)
        selected = torch.full((len(values), 1), current > 0, dtype=torch.bool)
        return SimpleNamespace(
            scales=current_scale, active=current_active, accept=lambda t: selected
        )

    monkeypatch.setattr(runtime, "observe", observe)
    adaptive, records = runtime.project(
        source,
        weight,
        None,
        geometry,
        None,
        source,
        mode="adaptive-a8",
        row_batch=2,
        seed_for_batch=seed,
    )
    assert torch.equal(adaptive[2:], uniform[2:])
    assert (
        records[0]["generated_rng_values"] == 0
        and records[1]["generated_rng_values"] > 0
    )


def test_row_granularity_retains_only_complete_low_precision_fanouts(monkeypatch):
    source, weight, geometry = operands()
    allowed = torch.tensor([[True, False], [False, True], [True, True], [False, False]])
    scale, active = source_grid(source)
    monkeypatch.setattr(
        runtime,
        "observe",
        lambda *a: SimpleNamespace(
            scales=scale, active=active, accept=lambda t: allowed
        ),
    )
    result, records = runtime.project(
        source,
        weight,
        None,
        geometry,
        None,
        source,
        mode="adaptive-a8",
        granularity="row",
        row_batch=4,
        seed_for_batch=lambda row: 193,
    )
    selected = records[0]["selected"]
    assert torch.equal(
        selected,
        torch.tensor([[False, False], [False, False], [True, True], [False, False]]),
    )
    assert (
        records[0]["rows_with_any_low_panel"]
        == records[0]["rows_with_all_low_panels"]
        == 1
    )
    native = functional.linear(source, weight)
    assert torch.equal(result[[0, 1, 3]], native[[0, 1, 3]])
    quantized = encode(source, scale, generator=torch.Generator("cpu").manual_seed(193))
    assert torch.equal(result[2], functional.linear(quantized, weight)[2])


def test_whole_row_bound_dispatches_the_row_observer_and_covers_each_pair_once(
    monkeypatch,
):
    source, weight, geometry = operands()
    allowed = torch.tensor([[False], [True], [False], [True]])
    scale, active = source_grid(source)
    monkeypatch.setattr(
        runtime,
        "observe_row",
        lambda *a: SimpleNamespace(
            scales=scale, active=active, accept=lambda t: allowed
        ),
    )

    def forbidden(*args):
        raise AssertionError("panel observer entered for whole-row risk")

    monkeypatch.setattr(runtime, "observe", forbidden)
    _, records = runtime.project(
        source,
        weight,
        None,
        geometry,
        None,
        source,
        mode="adaptive-a8",
        granularity="row-bound",
        row_batch=4,
        seed_for_batch=lambda row: 193,
    )
    assert torch.equal(records[0]["selected"], allowed.expand(4, 2))
    assert records[0]["receiving_macs"] == 4 * 257 * 129


def test_row_source_gathers_are_shared_across_output_panels(monkeypatch):
    source, weight, geometry = operands()
    allowed = torch.tensor([[False], [True], [False], [True]])
    scale, active = source_grid(source)
    monkeypatch.setattr(
        runtime,
        "observe_row",
        lambda *a: SimpleNamespace(
            scales=scale, active=active, accept=lambda t: allowed
        ),
    )
    consumed = []

    def receiving(values, weight, bias):
        consumed.append(values)
        return functional.linear(values, weight, bias)

    _, records = runtime.project(
        source,
        weight,
        None,
        geometry,
        None,
        source,
        mode="adaptive-a8",
        granularity="row-bound",
        row_batch=4,
        seed_for_batch=lambda row: 193,
        linear=receiving,
    )
    assert len(consumed) == 4
    assert consumed[0] is consumed[2] and consumed[1] is consumed[3]
    assert records[0]["materialized_source_gather_values"] == source.numel()
    assert records[0]["source_gather_policy"] == "shared-row-fanout"
