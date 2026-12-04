"""Preserved statistics, native arithmetic order and context restoration."""

from pathlib import Path
import sys

import torch
from timm.layers.grn import GlobalResponseNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from grn_storage_context import evaluate, modified_grns
from bf16_exponent_storage import encode as encode_exponents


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


def test_bf16_control_has_exact_fraction_bits_and_counts_actual_lossless_codec():
    torch.manual_seed(31)
    layer = GlobalResponseNorm(32).eval().requires_grad_(False)
    source = torch.randn(1, 3, 5, 32)
    with torch.inference_mode():
        _, record, arrays = evaluate(source, layer, "bf16-recomputed", sample=True)
    restored = source.to(torch.bfloat16).float().reshape(-1, 32).numpy()
    packed = encode_exponents(restored)
    assert record["lossless_bf16_exponent32"]["encoded_bytes"] == packed.payload_bytes
    assert record["lossless_bf16_first_input_actual_roundtrip"]
    assert not (arrays["sample_stored"].view("uint32") & 65535).any()


def test_family_storage_keeps_raw_states_and_prices_tags_and_plane_offsets():
    torch.manual_seed(79)
    layer = GlobalResponseNorm(384).eval().requires_grad_(False)
    source = torch.randn(1, 3, 5, 384)
    with torch.inference_mode():
        _, record, arrays = evaluate(
            source,
            layer,
            "recomputed",
            group=128,
            policy_name="shift468-t3",
            sample=True,
        )
    assert record["source_record"]["fp64_diagnostic_poststore_budget_violations"] == 0
    assert record["conditional_source_bytes"]["width_tag_bytes"] == 45
    assert record["conditional_source_bytes"]["plane_offset_bytes"] == 16
    assert arrays["source_budget_family"].shape == (15, 3, 7)
