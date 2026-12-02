"""Uniform FP8 controls use their own fixed weights and no INT8 risk metadata."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import array_identity
from audit_ltx_adaptive_projection import audit_call
from ltx_projection_context import prepare
from projection_fp8 import UniformGeometry, encode_source, prepare_weight
from projection_mixed_precision import project


@torch.inference_mode()
def test_fixed_fp8_preparation_uses_checkpoint_only_and_keeps_bias(tmp_path):
    model = torch.nn.Sequential(torch.nn.Linear(257, 129, dtype=torch.bfloat16))
    model.requires_grad_(False)
    weight, bias = model[0].weight.clone(), model[0].bias.clone()
    probe = {
        "weights": [
            {
                "checkpoint_key": "0.weight",
                "block": 0,
                "operation": "ffn_last",
                "native_weight_identity": array_identity(weight.float().numpy()),
            }
        ]
    }
    targets, records = prepare(
        model, probe, tmp_path, device="cpu", weight_format="fp8-e4m3"
    )
    expected, scales, _ = prepare_weight(weight)
    assert torch.equal(model[0].weight, expected) and torch.equal(model[0].bias, bias)
    assert isinstance(targets["0"].geometry, UniformGeometry)
    assert records[0]["scales_identity"] == array_identity(scales.numpy())
    assert not list(tmp_path.iterdir())


@torch.inference_mode()
def test_uniform_fp8_execution_matches_quantized_operands_and_preserves_input():
    source = (
        torch.arange(17 * 257).reshape(17, 257).remainder(47).float() / 13
    ).bfloat16()
    before = source.clone()
    weight = (
        torch.arange(129 * 257).reshape(129, 257).remainder(23).float().bfloat16() / 31
    )
    weight, _, _ = prepare_weight(weight)
    encoded, _, _ = encode_source(source)
    expected = functional.linear(encoded, weight)
    actual, records = project(
        source,
        weight,
        None,
        UniformGeometry(257, 129),
        None,
        None,
        mode="uniform-a8",
        rounding="rne",
        receiving_layout="row-wide",
        activation_format="fp8-e4m3",
        row_batch=17,
    )
    assert torch.equal(actual, expected) and torch.equal(source, before)
    record = records[0]
    assert record["generated_rng_values"] == record["useful_rng_source_values"] == 0
    assert record["low_windows"] == record["total_windows"] == 34
    assert record["receiving_macs"] == 17 * 257 * 129
    with pytest.raises(ValueError, match="uniform nearest-even"):
        project(
            source,
            weight,
            None,
            UniformGeometry(257, 129),
            None,
            None,
            mode="uniform-a8",
            activation_format="fp8-e4m3",
        )


def test_independent_auditor_accepts_fp8_only_under_its_explicit_uniform_contract():
    entry = {
        "input_shape": [1, 2, 257],
        "output_shape": [1, 2, 129],
        "mode": "uniform-a8",
        "activation_format": "fp8-e4m3",
        "rounding": "rne",
        "row_batch": 2,
        "receiving_layout": "row-wide",
        "low_windows": 4,
        "total_windows": 4,
        "receiving_products": 1,
        "receiving_macs": 2 * 257 * 129,
        "generated_rng_values": 0,
        "useful_rng_source_values": 0,
        "baseline_k128_partial_vectors": 12,
        "proposed_k256_or_k128_partial_vectors": 8,
        "rows_with_any_low_panel": 2,
        "rows_with_all_low_panels": 2,
    }
    tensors = {
        "selected": np.ones((2, 2), dtype=bool),
        "scales": np.ones((2, 2)),
        "active": np.ones((2, 2), dtype=bool),
        "gate": np.ones(129),
        "batch_seeds": np.array([-1], dtype=np.int64),
    }
    settings = {"activation_format": "fp8-e4m3", "receiving_layout": "row-wide"}
    counters, _ = audit_call(entry, tensors, settings)
    assert counters["proposed_k256_or_k128_partial_vectors"] == 8
    entry["activation_format"] = "int8"
    with pytest.raises(ValueError, match="source format differs"):
        audit_call(entry, tensors, settings)
    entry["activation_format"] = "fp8-e4m3"
    entry["rounding"] = "sr16"
    with pytest.raises(ValueError, match="uniform nearest-even"):
        audit_call(entry, tensors, settings)
