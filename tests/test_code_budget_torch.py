"""Whole Linear operator, context restoration and real source-store controls."""

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from code_budget_torch import POLICIES, modified_linears, transform


def test_padded_channels_and_hybrid_respect_observed_local_budget():
    generator = torch.Generator().manual_seed(42)
    values = torch.randn((2, 9, 96), generator=generator)
    for label in ("fine8", "budget4-t3", "prune2-t5", "hybrid4-prune2-t3"):
        output, record, masks = transform(values, POLICIES[label])
        assert output.shape == values.shape and output.dtype == torch.float32
        assert record["source_values"] == values.numel()
        if label != "fine8":
            assert record["fp64_diagnostic_poststore_budget_violations"] == 0
        assert masks["coarse"].dtype == np.uint8


def test_linear_context_restores_and_fine_baseline_is_explicit():
    torch.manual_seed(42)
    layer = torch.nn.Linear(32, 16).eval()
    source = torch.randn(4, 32)
    native = layer(source).detach()
    records, choices = [], {}
    with torch.inference_mode(), modified_linears(
        {"mlp": layer}, POLICIES["fine8"], records, choices
    ):
        changed = layer(source)
    assert torch.equal(layer(source).detach(), native)
    assert not torch.equal(changed, native)
    assert records[0]["logical_macs"] == 4 * 32 * 16
    assert records[0]["coarse_logical_macs"] == 0


def test_periodic_choice_is_content_independent_and_has_no_observer_summary():
    for source in (torch.ones(12, 256), torch.randn(12, 256)):
        _, record, masks = transform(source, POLICIES["periodic4-1of12"])
        selected = np.unpackbits(masks["coarse"], bitorder="little")[:12]
        assert selected.tolist() == [1] + [0] * 11
        assert record["coarse_groups"] == 1 and record["summary_array_bytes"] == 0


def test_rotating_phase_does_not_lock_one_channel_group():
    _, record, masks = transform(torch.ones(12, 512), POLICIES["phase4-1of12"])
    selected = np.unpackbits(masks["coarse"], bitorder="little")[:24].reshape(12, 2)
    assert selected.sum(0).tolist() == [1, 1]
    assert record["summary_array_bytes"] == 0


def test_storage_group_can_differ_from_later_linear_reduction_group():
    source = torch.cat((torch.full((1, 128), 127.0), torch.full((1, 128), 12700.0)), -1)
    fine, a, _ = transform(source, POLICIES["fine8"], group=128)
    coarse, b, _ = transform(source, POLICIES["fine8"], group=256)
    assert a["groups"] == 2 and b["groups"] == 1
    assert torch.equal(fine, source)
    assert not torch.equal(coarse, source)


def test_precision_families_respect_actual_stored_source_error_and_keep_state():
    source = torch.randn(4, 384, generator=torch.Generator().manual_seed(37))
    for mapping in ("linear", "shift"):
        for exponent in (2, 3, 4):
            _, record, arrays = transform(
                source,
                POLICIES[f"{mapping}468-t{exponent}"],
                group=128,
                storage_diagnostics=True,
            )
            assert record["fp64_diagnostic_poststore_budget_violations"] == 0
            assert (
                record["coarse4_groups"] + record["coarse6_groups"]
                == record["coarse_groups"]
            )
            assert sum(record["selected_width_values"].values()) == source.numel()
            assert arrays["budget_family"].shape == (
                4,
                3,
                8 if mapping == "linear" else 7,
            )
