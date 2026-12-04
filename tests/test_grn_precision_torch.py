"""Paired graph semantics, actual current statistics and exception restoration."""

import copy
from pathlib import Path
import sys

import numpy as np
import pytest
from timm.layers.mlp import GlobalResponseNormMlp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bf16_exponent_storage import encode_stream
from grn_precision_torch import CASES, bf16_stream_bytes, changed_mlps, prepare, receive
from grn_gain_placement import source
from array_evidence_audit import array_identity


def fixture():
    torch.manual_seed(20261205)
    torch.set_num_threads(2)
    model = (
        torch.nn.Sequential(GlobalResponseNormMlp(8, 32), GlobalResponseNormMlp(8, 32))
        .eval()
        .requires_grad_(False)
    )
    for layer in model:
        layer.grn.weight.uniform_(-0.9, 0.9)
        layer.grn.bias.uniform_(-0.5, 0.5)
    return model, torch.randn(1, 3, 5, 8)


@pytest.mark.parametrize("case", [c for c in CASES if c != "native"])
def test_real_two_mlp_graph_uses_actual_current_stats_and_restores(case):
    model, x = fixture()
    mlps = dict(model.named_children())
    bank, _ = prepare(mlps)
    original_forwards = {name: layer.forward for name, layer in mlps.items()}
    native_sources = []
    hooks = [
        layer.drop1.register_forward_hook(
            lambda m, args, out: native_sources.append(out.clone())
        )
        for layer in model
    ]
    with torch.inference_mode():
        before = model(x)
    for hook in hooks:
        hook.remove()
    seen = []
    hooks = [
        layer.drop1.register_forward_hook(lambda m, args, out: seen.append(out.clone()))
        for layer in model
    ]
    records, arrays = [], {}
    with torch.inference_mode(), changed_mlps(mlps, bank, case, records, arrays):
        changed = model(x)
    for hook in hooks:
        hook.remove()
    assert changed.shape == before.shape and torch.isfinite(changed).all()
    assert len(records) == len(seen) == 2
    for name, row, actual in zip(mlps, records, seen, strict=True):
        g = actual.norm(p=2, dim=(1, 2), keepdim=True)
        np.testing.assert_array_equal(
            g.numpy().view(np.uint32),
            arrays[row["trace_prefix"] + "-original_g"].view(np.uint32),
        )
        assert row["source_identity"] == array_identity(actual.numpy())
        assert row["used_original_current_statistics"]
        assert mlps[name].forward == original_forwards[name]
    native_second_g = native_sources[1].norm(p=2, dim=(1, 2), keepdim=True)
    assert not np.array_equal(
        native_second_g.numpy(), arrays[records[1]["trace_prefix"] + "-original_g"]
    )
    if case == "early8-w":
        first = source(seen[0].numpy(), "raw8")
        assert records[0]["matrix_code_identity"] == array_identity(first.codes)
        assert records[0]["current_weight_quantized_values"] == 32 * 8
        assert records[0]["current_matrix_quantized_values"] == 0
    with torch.inference_mode():
        after = model(x)
    assert before.numpy().tobytes() == after.numpy().tobytes()


def test_weights_only_matches_real_native_grn_graph_with_same_weight_preparation():
    model, x = fixture()
    reference = copy.deepcopy(model)
    bank, _ = prepare(dict(model.named_children()))
    for name, layer in reference.named_children():
        layer.fc2.weight.copy_(torch.from_numpy(bank[name].fixed.values))
    records, arrays = [], {}
    with torch.inference_mode():
        expected = reference(x)
        with changed_mlps(
            dict(model.named_children()), bank, "weights8", records, arrays
        ):
            actual = model(x)
        with changed_mlps(dict(model.named_children()), bank, "paired-float", [], {}):
            paired = model(x)
    assert actual.numpy().tobytes() == expected.numpy().tobytes()
    torch.testing.assert_close(paired, expected, rtol=2e-6, atol=2e-7)


def test_exception_restores_native_forward_and_parameters():
    model, x = fixture()
    mlps = dict(model.named_children())
    bank, _ = prepare(mlps)
    original = {name: value.clone() for name, value in model.state_dict().items()}
    with torch.inference_mode():
        before = model(x)
    with pytest.raises(RuntimeError, match="interrupt"):
        with changed_mlps(mlps, bank, "early8-w", [], {}):
            model(x)
            raise RuntimeError("interrupt")
    with torch.inference_mode():
        after = model(x)
    assert before.numpy().tobytes() == after.numpy().tobytes()
    for name, value in model.state_dict().items():
        assert value.numpy().tobytes() == original[name].numpy().tobytes()


def test_preserved_norms_are_not_recomputed_from_the_lossy_source():
    model, _ = fixture()
    layer = model[0]
    pair = prepare({"m": layer})[0]["m"]
    torch.manual_seed(91)
    x = torch.randn(1, 4, 4, 32)
    _, row, arrays = receive(x, layer, pair, "early8-w")
    expected = x.norm(p=2, dim=(1, 2), keepdim=True)
    recomputed = torch.from_numpy(source(x.numpy(), "raw8").values()).norm(
        p=2, dim=(1, 2), keepdim=True
    )
    np.testing.assert_array_equal(arrays["original_g"], expected.numpy())
    assert not np.array_equal(arrays["original_g"], recomputed.numpy())
    assert row["used_original_current_statistics"]


def test_lossless_size_control_matches_real_sequential_codec_and_counts_plane_index():
    raw = np.array(
        [0, 0x8000, 1, 0x3F80, 0x3F81, 0x0080, 0x7F7F, 0xFF7F] * 8, np.uint16
    )
    values = (raw.astype(np.uint32) << 16).view(np.float32).reshape(1, 1, 2, 32)
    count = bf16_stream_bytes(values)
    encoded = encode_stream(values.reshape(-1, 32))
    assert count["sequential_bytes"] == encoded.payload_bytes
    assert count["plane_index_bytes"] == 8
    assert count["escapes"] > 0


def test_rejects_training_or_non_cpu_float32_inputs():
    model, _ = fixture()
    with pytest.raises(ValueError, match="eval CPU"):
        prepare({"m": model[0].train()})
    model.eval()
    pair = prepare({"m": model[0]})[0]["m"]
    with pytest.raises(ValueError, match="CPU FP32"):
        receive(
            torch.ones(1, 2, 2, 32, dtype=torch.float64), model[0], pair, "early8-a"
        )
