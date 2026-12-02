"""Shared storage must preserve the live policy, epilogues and inverse shapes."""

from pathlib import Path
import sys
import weakref

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paired_bilinear_runtime as runtime
from paired_bilinear_convolution import convolution
from paired_shared_weights import candidates, prepare
from zero_product_rows import elide_zero_rows


@pytest.fixture(scope="module")
def families():
    g = torch.Generator().manual_seed(7406)
    weight = torch.randn(129, 257, 3, 3, generator=g)
    return {
        name: runtime.prepare(weight, family=name, observer_format="ipot8-r12")
        for name in ("f2", "sfc46")
    }


@pytest.mark.parametrize(
    "mask", [[False, False, False], [True, True, True], [True, False, True]]
)
def test_current_policy_and_all_output_bytes_match(families, mask, monkeypatch):
    g = torch.Generator().manual_seed(7407)
    patches = torch.randn(3, 257, 6, 6, generator=g)
    monkeypatch.setattr(runtime, "choose", lambda a, b, margin: torch.tensor(mask))
    shared, plan = prepare(families)
    with elide_zero_rows() as baseline_work:
        expected, before, labels = runtime.evaluate(patches, families)
    with elide_zero_rows() as shared_work:
        actual, after, trace = runtime.evaluate(patches, shared, shared_plan=plan)
    assert torch.equal(actual, expected)
    assert all(torch.equal(value, trace[key]) for key, value in labels.items())
    assert before["observer"] == after["observer"]
    assert before["integer_partial_vectors"] == after["integer_partial_vectors"]
    assert (
        baseline_work["selected_row_n128_windows"]
        == shared_work["selected_row_n128_windows"]
    )
    savings = after["shared_receiver"]["conditional_saved_panel_requests"]
    assert (savings > 0) == (any(mask) and not all(mask))
    assert after["shared_receiver"]["selected_source_materialization_bytes"] > 0


def test_multibatch_convolution_keeps_distinct_epoch_traces(families, monkeypatch):
    g = torch.Generator().manual_seed(7408)
    values = torch.randn(1, 257, 7, 9, generator=g)
    monkeypatch.setattr(
        runtime, "choose", lambda a, b, margin: torch.arange(len(a)) % 2 == 0
    )
    shared, plan = prepare(families)
    expected, old, _ = convolution(values, families, tile_batch=2)
    actual, stats, traces = convolution(values, shared, tile_batch=2, shared_plan=plan)
    assert torch.equal(actual, expected)
    assert stats["integer_partial_vectors"] == old["integer_partial_vectors"]
    assert stats["prepared_weight_code_bytes"] == plan.weights.bank.storage_bytes
    assert stats["independent_weight_code_bytes"] >= stats["prepared_weight_code_bytes"]
    assert len(traces["selected_sfc46"]) == stats["regions"] == 6
    for epoch in range(3):
        assert f"shared_epoch_{epoch:06d}_fused_panel_requests" in traces
    assert stats["shared_receiver"]["conditional_saved_panel_requests"] > 0


def test_original_first_code_allocation_is_not_retained_by_runtime_views():
    weight = torch.arange(5 * 3 * 9).float().reshape(5, 3, 3, 3) / 17
    families = {
        name: runtime.prepare(weight, family=name, observer_format=None)
        for name in ("f2", "sfc46")
    }
    original = weakref.ref(families["f2"].weights.codes)
    shared, plan = prepare(families)
    del families
    assert original() is None
    assert all(plan.weights.accepted_aliases)
    assert shared["f2"].weights.bank is shared["sfc46"].weights.bank
    mapping, exponents = candidates()
    assert len(set(mapping)) == 16 and set(exponents) == {0, 1, 2}


def test_mismatching_plan_and_forced_shared_views_are_rejected(families):
    shared, plan = prepare(families)
    patches = torch.ones(1, 257, 6, 6)
    with pytest.raises(ValueError, match="matching shared weight views"):
        runtime.evaluate(patches, families, shared_plan=plan)
    with pytest.raises(ValueError, match="matching shared weight views"):
        runtime.evaluate(patches, shared, mode="f2", shared_plan=plan)
