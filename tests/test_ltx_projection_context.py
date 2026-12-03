"""Actual Accelerate offload exposes parent gates and restores leaf forwards."""

from pathlib import Path
import sys

import pytest
import torch
from accelerate import cpu_offload

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ltx_projection_context import ExecutionState, Target, modified
from projection_risk_torch import Geometry
from stochastic_projection_risk import prepare_geometry
from projection_scale_formats import encode_source


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale_shift_table = torch.nn.Parameter(torch.zeros(6, 2))
        self.norm2 = torch.nn.Identity()
        self.attn1 = torch.nn.Module()
        self.attn1.to_out = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
        self.ff = torch.nn.Module()
        self.ff.net = torch.nn.ModuleList(
            [torch.nn.Identity(), torch.nn.Identity(), torch.nn.Linear(2, 2)]
        )

    def forward(self, hidden_states, encoder_hidden_states, temb):
        gates = self.scale_shift_table[None, None] + temb.reshape(1, 1, 6, 2)
        hidden_states = (
            hidden_states + self.attn1.to_out[0](hidden_states) * gates[:, :, 2]
        )
        return (
            hidden_states + self.ff.net[2](self.norm2(hidden_states)) * gates[:, :, 5]
        )


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer_blocks = torch.nn.ModuleList([Block()])

    def forward(self, values, temb):
        return self.transformer_blocks[0](values, None, temb)


def setup():
    model = Model().bfloat16().eval().requires_grad_(False)
    targets = {}
    for operation, suffix in [
        ("self_attention_out", "attn1.to_out.0"),
        ("ffn_last", "ff.net.2"),
    ]:
        name = "transformer_blocks.0." + suffix
        weight = model.get_submodule(name).weight.float().numpy().T
        targets[name] = Target(
            name, 0, operation, Geometry.from_numpy(prepare_geometry(weight), "cpu")
        )
    return model, targets


@torch.inference_mode()
def test_panel_control_reads_real_materialized_gates_and_restores_forward():
    model, targets = setup()
    source = torch.arange(4).reshape(1, 2, 2).bfloat16() / 4
    temb = torch.ones(1, 1, 12, dtype=torch.bfloat16)
    expected = model(source, temb)
    cpu_offload(model, execution_device=torch.device("cpu"))
    originals = {name: model.get_submodule(name)._old_forward for name in targets}
    records = []
    with modified(
        model,
        targets,
        ExecutionState(),
        lambda row, arrays: records.append((row, arrays)),
        mode="panel-a16",
    ):
        actual = model(source, temb)
    assert torch.equal(actual, expected) and len(records) == 2
    assert sum(row["receiving_macs"] for row, arrays in records) == 16
    for name in targets:
        assert model.get_submodule(name)._old_forward is originals[name]
    block = model.transformer_blocks[0]
    assert (
        not block._forward_pre_hooks
        and not block._forward_hooks
        and not block.norm2._forward_pre_hooks
    )


@pytest.mark.parametrize("format", ["dyadic3", "linear"])
@torch.inference_mode()
def test_offloaded_model_consumes_general_scale_source_at_both_live_projections(format):
    model, targets = setup()
    source = torch.tensor([[[0.125, -0.75], [1.25, 0.375]]], dtype=torch.bfloat16)
    temb = torch.ones(1, 1, 12, dtype=torch.bfloat16)
    block = model.transformer_blocks[0]
    first, _, _ = encode_source(source.reshape(-1, 2), format=format)
    intermediate = source + block.attn1.to_out[0](first.reshape_as(source))
    second, _, _ = encode_source(intermediate.reshape(-1, 2), format=format)
    expected = intermediate + block.ff.net[2](second.reshape_as(source))
    cpu_offload(model, execution_device=torch.device("cpu"))
    records = []
    with modified(
        model,
        targets,
        ExecutionState(),
        lambda row, arrays: records.append((row, arrays)),
        mode="uniform-a8",
        rounding="rne",
        activation_scale_format=format,
    ):
        actual = model(source, temb)
    assert torch.equal(actual, expected) and len(records) == 2
    assert all(row["activation_scale_format"] == format for row, arrays in records)
    assert sum(row["receiving_macs"] for row, arrays in records) == 16


def test_hooks_and_forwards_restore_if_caller_raises():
    model, targets = setup()
    cpu_offload(model, execution_device=torch.device("cpu"))
    originals = {name: model.get_submodule(name)._old_forward for name in targets}
    with pytest.raises(RuntimeError):
        with modified(
            model, targets, ExecutionState(), lambda *args: None, mode="panel-a16"
        ):
            raise RuntimeError("interrupted experiment")
    for name in targets:
        assert model.get_submodule(name)._old_forward is originals[name]
    assert not model.transformer_blocks[0]._forward_pre_hooks
