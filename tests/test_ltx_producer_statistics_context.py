"""Real RMSNorm and Accelerate controls bind self/FFN residuals separately."""

from pathlib import Path
import sys

from accelerate import cpu_offload
from diffusers.models.normalization import RMSNorm
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ltx_projection_context import ExecutionState, modified
from test_ltx_projection_context import setup


def model_with_norms():
    model, targets = setup()
    block = model.transformer_blocks[0]
    block.norm1 = RMSNorm(2, eps=1e-6, elementwise_affine=False)
    block.norm2 = RMSNorm(2, eps=1e-6, elementwise_affine=False)

    def forward(hidden_states, encoder_hidden_states, temb):
        gates = block.scale_shift_table[None, None] + temb.reshape(1, 1, 6, 2)
        hidden_states = (
            hidden_states
            + block.attn1.to_out[0](block.norm1(hidden_states)) * gates[:, :, 2]
        )
        # Cross-attention changes the carried residual before the FFN norm.
        hidden_states = hidden_states + 0.125
        return (
            hidden_states + block.ff.net[2](block.norm2(hidden_states)) * gates[:, :, 5]
        )

    block.forward = forward
    return model, targets


def inputs():
    return torch.tensor(
        [[[0.25, 0.75], [1.5, -0.5]]], dtype=torch.bfloat16
    ), torch.ones(1, 1, 12, dtype=torch.bfloat16)


@torch.no_grad()
def test_a16_capture_preserves_complete_block_bytes_and_uses_the_right_residual():
    model, targets = model_with_norms()
    values, temb = inputs()
    block = model.transformer_blocks[0]
    references = []
    handles = [
        m.register_forward_pre_hook(
            lambda module, args: references.append(args[0].clone())
        )
        for m in (block.norm1, block.norm2)
    ]
    expected = model(values, temb)
    for handle in handles:
        handle.remove()
    cpu_offload(model, execution_device=torch.device("cpu"))
    originals = [block.norm1.forward, block.norm2.forward]
    records = []
    with modified(
        model,
        targets,
        ExecutionState(),
        lambda row, arrays: records.append((row, arrays)),
        mode="panel-a16",
        granularity="row-bound",
        residual_statistics="producer-rms",
    ):
        actual = model(values, temb)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert len(records) == 2 and not torch.equal(references[0], references[1])
    for reference, (row, arrays) in zip(references, records, strict=True):
        norm = reference.double().square().sum(-1).numpy().reshape(-1)
        assert (arrays["rms_lower"] <= norm).all()
        assert arrays["rms_valid"].all()
        assert row["producer_source_version_checked"] is True
        assert row["producer_statistic_rows"] == 2
        assert row["producer_domain_values_checked"] == 4
        assert row["residual_norm_read_values"] == 0
        assert row["producer_source_shape"] == [1, 2, 2]
    assert block.norm1.forward == originals[0] and block.norm2.forward == originals[1]
    assert not block._forward_pre_hooks and not block._forward_hooks


@torch.no_grad()
def test_adaptive_context_passes_the_lower_norm_to_the_receiving_policy():
    model, targets = model_with_norms()
    values, temb = inputs()
    cpu_offload(model, execution_device=torch.device("cpu"))
    records = []
    with modified(
        model,
        targets,
        ExecutionState(),
        lambda row, arrays: records.append((row, arrays)),
        mode="adaptive-a8",
        granularity="row-bound",
        residual_statistics="producer-rms",
    ):
        model(values, temb)
    assert len(records) == 2
    for row, arrays in records:
        assert np.array_equal(
            arrays["residual_panel_squared"][:, 0],
            arrays["rms_lower"].astype(np.float64),
        )
        expected = (
            arrays["bound_squared"][:, 0] <= 0.05**2 * arrays["rms_lower"]
        ) & arrays["rms_valid"]
        assert np.array_equal(arrays["selected"][:, 0], expected)
        assert row["residual_norm_read_values"] == 0


@torch.no_grad()
def test_every_patched_norm_and_projection_restores_after_a_collector_failure():
    model, targets = model_with_norms()
    values, temb = inputs()
    cpu_offload(model, execution_device=torch.device("cpu"))
    block = model.transformer_blocks[0]
    originals = [block.norm1.forward, block.norm2.forward]
    old = {name: model.get_submodule(name)._old_forward for name in targets}

    def fail(*args):
        raise RuntimeError("collector interrupted")

    with pytest.raises(RuntimeError, match="collector interrupted"):
        with modified(
            model,
            targets,
            ExecutionState(),
            fail,
            mode="panel-a16",
            granularity="row-bound",
            residual_statistics="producer-rms",
        ):
            model(values, temb)
    assert block.norm1.forward == originals[0] and block.norm2.forward == originals[1]
    assert all(
        model.get_submodule(name)._old_forward is original
        for name, original in old.items()
    )
    assert not block._forward_pre_hooks and not block._forward_hooks


def test_producer_statistic_mode_rejects_a_panel_contract_before_hooking():
    model, targets = model_with_norms()
    with pytest.raises(ValueError, match="whole-row"):
        with modified(
            model,
            targets,
            ExecutionState(),
            lambda *args: None,
            mode="adaptive-a8",
            residual_statistics="producer-rms",
        ):
            pass
    assert not model.transformer_blocks[0]._forward_pre_hooks
