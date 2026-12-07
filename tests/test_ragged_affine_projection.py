from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bounded_projection_refinement import weight_bank
from fp32_affine_range import encode as encode_fp32
from post_affine_control import encode as encode8
from ragged_affine_projection import prepare_weights, project
from unsigned_affine9 import encode as encode9


@pytest.mark.parametrize(
    "bits,arithmetic,mean",
    [
        (8, "reference", "none"),
        (9, "reference", "none"),
        (8, "reference", "valid"),
        (9, "reference", "padded"),
        (8, "fp32", "valid"),
        (9, "fp32", "valid"),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_ragged_M_K_N_bias_and_observed_integer_call_counts(
    bits, arithmetic, mean, device, monkeypatch
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.5)
    rng = np.random.default_rng(9071)
    native = rng.standard_normal((17, 320)).astype(np.float32)
    w = rng.standard_normal((147, 320)).astype(np.float32)
    bias = rng.standard_normal(147).astype(np.float32)
    weights = prepare_weights(w, bias)
    values = torch.from_numpy(native).to(device)
    calls = []
    primitive = torch._int_mm

    def recorded(a, b):
        calls.append((tuple(a.shape), tuple(b.shape)))
        return primitive(a, b)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "_int_mm", recorded)
        actual, record = project(
            values, weights, bits=bits, arithmetic=arithmetic, mean=mean
        )
    expected = np.zeros((17, 256), np.float32)
    for group, valid in enumerate((256, 64)):
        x = np.zeros((1, 17, 256), np.float32)
        x[0, :, :valid] = native[:, group * 256 : group * 256 + valid]
        if arithmetic == "fp32":
            s = encode_fp32(x, bits=bits)[0]
        else:
            s = encode9(x) if bits == 9 else encode8(x, mode="zero-point8")
        for panel in range(2):
            wp = np.zeros((128, 256), np.float32)
            n = min(128, 147 - panel * 128)
            wp[:n, :valid] = w[
                panel * 128 : panel * 128 + n, group * 256 : group * 256 + valid
            ]
            bank, scales = weight_bank(wp)
            bank = bank[0]
            if mean == "none":
                q = s.codes[0].astype(np.int64) + s.centers[0, :, None]
            else:
                q = s.codes[0].astype(np.int64) - (128 if bits == 9 else 0)
            dot = q @ bank.astype(np.int64)
            part = dot.astype(np.float32) * s.steps[0, :, None]
            part *= scales[None]
            if mean != "none":
                width = valid if mean == "valid" else 256
                inv = np.float32(1 / width)
                mu = x[0, :, :width].sum(-1, dtype=np.float32) * inv
                qm = q[:, :width].sum(-1, dtype=np.int64).astype(np.float32) * inv
                offset = mu - qm * s.steps[0]
                sums = bank.sum(0, dtype=np.int32).astype(np.float32) * scales
                part += offset[:, None] * sums[None]
            np.add(
                expected[:, panel * 128 : (panel + 1) * 128],
                part,
                out=expected[:, panel * 128 : (panel + 1) * 128],
            )
    expected = expected[:, :147] + bias[None]
    np.testing.assert_array_equal(
        actual.cpu().numpy().view(np.uint32), expected.view(np.uint32)
    )
    assert record["valid_k_per_group"] == [256, 64]
    assert record["zero_weight_n_padding"] == 109
    assert record["host_low_dot_calls"] == 4
    assert record["host_high_dot_calls"] == 4 * int(bits == 9)
    assert len(calls) == 4 * (1 + int(bits == 9))
    assert record["host_low_dot_row_vectors"] == 4 * (32 if device == "cuda" else 17)


def test_valid_K_mean_repairs_full_bias_while_padded_mean_dilutes_it():
    x = np.full((3, 64), 255, np.float32)
    x[:, 0] = 0.5
    w = np.full((5, 64), 15.875, np.float32)
    prepared = prepare_weights(w)
    native = x.astype(np.float64) @ w.astype(np.float64).T
    outputs = {}
    for mean in ("none", "padded", "valid"):
        outputs[mean] = project(torch.from_numpy(x), prepared, bits=8, mean=mean)[
            0
        ].numpy()
    np.testing.assert_array_equal(outputs["valid"], native)
    np.testing.assert_array_equal(
        outputs["padded"] - native, np.float32(0.75) * (outputs["none"] - native)
    )


def test_unquantized_source_control_has_no_observer_and_adds_bias_once():
    x = (np.arange(3 * 320, dtype=np.float32).reshape(3, 320) % 7 - 3) / 8
    w = (np.arange(5 * 320, dtype=np.float32).reshape(5, 320) % 9 - 4) / 32
    bias = np.arange(5, dtype=np.float32) / 4
    prepared = prepare_weights(w, bias)
    actual, record = project(torch.from_numpy(x), prepared, bits=None)
    expected = np.zeros((3, 128), np.float32)
    for group, valid in enumerate((256, 64)):
        wp = np.zeros((128, 256), np.float32)
        wp[:5, :valid] = w[:, group * 256 : group * 256 + valid]
        bank, steps = weight_bank(wp)
        partial = (
            x[:, group * 256 : group * 256 + valid].astype(np.float64)
            @ bank[0, :valid].astype(np.float64)
        ).astype(np.float32)
        partial *= steps[None]
        expected += partial
    expected = expected[:, :5] + bias[None]
    np.testing.assert_array_equal(
        actual.numpy().view(np.uint32), expected.view(np.uint32)
    )
    assert record["observer_work"] is None
    assert record["actual_normalization_values"] == 0
    assert record["host_high_dot_calls"] == 0


@pytest.mark.parametrize("rows", [1, 16, 129])
def test_cuda_small_and_trailing_M_tiles_match_cpu(rows):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.cuda.set_per_process_memory_fraction(0.5)
    rng = np.random.default_rng(9072)
    x = torch.from_numpy(rng.standard_normal((rows, 64)).astype(np.float32))
    weights = prepare_weights(rng.standard_normal((8, 64)).astype(np.float32))
    for bits in (8, 9):
        expected, _ = project(x, weights, bits=bits, mean="valid")
        actual, record = project(x.cuda(), weights, bits=bits, mean="valid")
        np.testing.assert_array_equal(actual.cpu().numpy(), expected.numpy())
        assert record["executed_prepared_source_rows"] == (160 if rows == 129 else 32)
        assert record["logical_source_rows"] == rows
