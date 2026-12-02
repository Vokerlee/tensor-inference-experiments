"""Independent tiny-graph work contracts for component shape profiling."""

from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from profile_ltx_pipeline import component


class Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.input = torch.nn.Linear(5, 8)
        self.output = torch.nn.Linear(8, 5)

    def forward(self, values):
        q = self.input(values).reshape(2, 3, 2, 4).transpose(1, 2)
        attention = functional.scaled_dot_product_attention(q, q, q)
        return self.output(attention.transpose(1, 2).reshape(2, 3, 8))


def test_projections_are_observed_once_and_attention_is_not_double_charged():
    with torch.device("meta"):
        model = Attention().eval()
        values = torch.empty(2, 3, 5)
        result = component(model, lambda: model(values))
    rows = result["linear_projections"]
    assert len(rows) == 2
    assert [(r["M"], r["K"], r["N"]) for r in rows] == [(6, 5, 8), (6, 8, 5)]
    assert sum(r["macs"] for r in rows) == 480
    assert result["geometry"]["attention_macs"] == 288
    assert result["geometry"]["matrix_and_convolution_macs"] == 768
    assert result["geometry"]["independent_dispatch_flops"] == 1536
    assert rows[0]["interface"]["bf16"]["vector_count"] == 6


def test_depthwise_three_dimensional_convolution_is_counted_by_the_same_inventory():
    with torch.device("meta"):
        model = torch.nn.Conv3d(2, 2, 3, padding=1, groups=2).eval()
        values = torch.empty(1, 2, 3, 5, 7)
        result = component(model, lambda: model(values))
    assert result["geometry"]["matrix_and_convolution_macs"] == 5670
    assert result["geometry"]["independent_dispatch_flops"] == 11340
    assert result["linear_projections"] == []


def test_real_parameters_are_rejected_before_profiling():
    model = torch.nn.Linear(3, 5)
    with pytest.raises(ValueError, match="meta"):
        component(model, lambda: model(torch.ones(1, 3)))
