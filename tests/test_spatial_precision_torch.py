"""Affine commutation, physical tails, row elision and wrapper restoration."""

from pathlib import Path
import sys

import numpy as np
import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_precision_torch import changed_linears, spatial_linear


@pytest.mark.parametrize("case", ("auto-t4", "energy-t6"))
@torch.inference_mode()
def test_constant_source_row_elision_preserves_bias_and_integer_affine_values(case):
    value = torch.ones(1, 8, 8, 384)
    weight = torch.arange(96 * 384, dtype=torch.float32).reshape(96, 384) % 15 - 7
    bias = torch.arange(96, dtype=torch.float32)
    output, record, _ = spatial_linear(value, weight, bias, case, size=8)
    torch.testing.assert_close(
        output, torch.nn.functional.linear(value, weight, bias), rtol=0, atol=0
    )
    assert record["retained_rows"] == 1 and record["dense_rows"] == 64
    assert record["retained_k256_n128_products"] == 512 * 128
    assert record["valid_final_fp32_bytes"] == 64 * 96 * 4


@torch.inference_mode()
def test_raw_basis_affine_control_and_odd_edges_use_every_real_row():
    generator = torch.Generator().manual_seed(7)
    value = torch.randint(-7, 8, (1, 7, 9, 96), generator=generator).float()
    weight = torch.randint(-7, 8, (192, 96), generator=generator).float()
    bias = torch.arange(192, dtype=torch.float32)
    output, record, _ = spatial_linear(value, weight, bias, "basis-raw", size=4)
    torch.testing.assert_close(
        output, torch.nn.functional.linear(value, weight, bias), rtol=0, atol=0
    )
    assert record["direct_edge_rows"] == 31
    assert record["retained_rows"] == 63
    assert record["dense_k256_n128_products"] == 63 * 256 * 256


@torch.inference_mode()
def test_context_restores_forward_after_failure_and_non_native_weights_are_explicit():
    layer = torch.nn.Linear(96, 128)
    original = layer.forward
    records, arrays = [], {}
    try:
        with changed_linears(
            {"layer": layer},
            {"layer": torch.zeros_like(layer.weight)},
            "weights8",
            records,
            arrays,
        ):
            result = layer(torch.ones(1, 2, 2, 96))
            torch.testing.assert_close(
                result, layer.bias.expand(1, 2, 2, 128), rtol=0, atol=0
            )
            raise RuntimeError("test restoration")
    except RuntimeError:
        pass
    assert layer.forward == original
    assert len(records) == 1 and arrays["call0000-widths"].shape == (4,)
