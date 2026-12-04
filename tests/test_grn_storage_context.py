"""Preserved statistics, native arithmetic order and context restoration."""

from pathlib import Path
import sys

import torch
from timm.layers.grn import GlobalResponseNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from grn_storage_context import evaluate, modified_grns


def test_unquantized_order_matches_timm_and_context_restores():
    torch.manual_seed(19)
    layer = GlobalResponseNorm(32).eval().requires_grad_(False)
    layer.weight.copy_(torch.randn(32))
    source = torch.randn(1, 3, 5, 32)
    expected = layer(source)
    records, choices = [], {}
    with torch.inference_mode(), modified_grns(
        {"grn": layer}, "fp32-order", records, choices
    ):
        assert torch.equal(layer(source), expected)
    assert torch.equal(layer(source), expected)
    assert records[0]["grn_local_error_squared"] == 0


def test_preserved_and_recomputed_modes_use_identical_encoded_source():
    torch.manual_seed(29)
    layer = GlobalResponseNorm(32).eval().requires_grad_(False)
    layer.weight.copy_(torch.randn(32))
    source = torch.randn(1, 3, 5, 32)
    with torch.inference_mode():
        a, ra, aa = evaluate(source, layer, "preserved", sample=True)
        b, rb, ab = evaluate(source, layer, "recomputed", sample=True)
    assert (aa["sample_stored"] == ab["sample_stored"]).all()
    assert (aa["original_g"] == ab["original_g"]).all()
    assert not torch.equal(a, b)
    assert ra["used_original_statistics"] and not rb["used_original_statistics"]
