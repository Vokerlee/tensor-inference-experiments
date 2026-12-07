from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bounded_projection_refinement import weight_bank
from ltx_projection_quality import MODE_BITS, projection
from post_affine_control import encode as encode8
from unsigned_affine9 import encode as encode9
from fp32_affine_range import encode as encode_fp32


@pytest.mark.parametrize("base_mode", ("a8w8", "a9w8", "d4d-m9d8w8"))
@pytest.mark.parametrize("range_arithmetic", ("reference", "fp32"))
def test_folded_multi_group_projection_matches_dense_reference_and_actual_dot_calls(
    base_mode, range_arithmetic, monkeypatch
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.cuda.set_per_process_memory_fraction(0.5)
    rng = np.random.default_rng(9076)
    values = torch.from_numpy(
        (rng.standard_normal((2, 128, 512)) + 2).astype(np.float32)
    ).to("cuda", torch.bfloat16)
    values[:, -1] = 0
    values[0, 0, :256] = (
        torch.arange(256, device="cuda", dtype=torch.float32) - 127.5
    ).to(torch.bfloat16)
    weights = torch.from_numpy(rng.standard_normal((256, 512)).astype(np.float32)).to(
        "cuda", torch.bfloat16
    )
    bias = torch.from_numpy(rng.standard_normal(256).astype(np.float32)).to(
        "cuda", torch.bfloat16
    )
    _, baseline = projection(values, weights, bias, mode=base_mode)
    calls = []
    primitive = torch._int_mm

    def recorded(left, right):
        calls.append((tuple(left.shape), tuple(right.shape)))
        return primitive(left, right)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "_int_mm", recorded)
        actual, record = projection(
            values,
            weights,
            bias,
            mode=base_mode
            + ("-fp32" if range_arithmetic == "fp32" else "")
            + "-floating-mean",
        )
    raw = values.float().cpu().numpy()
    transformed = base_mode.startswith("d4d-")
    if transformed:
        raw = np.stack((np.float32(0.5) * (raw[1] + raw[0]), raw[1] - raw[0]))
    native_weights = weights.float().cpu().numpy()
    expected = np.zeros((2, 128, 256), np.float32)
    bits = MODE_BITS[base_mode]
    for group in range(2):
        for coordinate, width in enumerate(bits):
            chunk = raw[coordinate : coordinate + 1, :, group * 256 : (group + 1) * 256]
            if range_arithmetic == "fp32":
                source = encode_fp32(chunk, bits=width)[0]
            elif width == 9:
                source = encode9(chunk)
            else:
                source = encode8(chunk, mode="zero-point8")
            codes = source.codes[0].astype(np.int64) - (128 if width == 9 else 0)
            offset = (
                chunk.mean(-1, dtype=np.float32)[0]
                - (
                    source.codes[0].sum(-1, dtype=np.int32).astype(np.float32)
                    / np.float32(256)
                    - np.float32(128 if width == 9 else 0)
                )
                * source.steps[0]
            )
            for first in (0, 128):
                bank, scales = weight_bank(
                    native_weights[first : first + 128, group * 256 : (group + 1) * 256]
                )
                exact = codes @ bank[0].astype(np.int64)
                part = exact.astype(np.float32) * source.steps[0, :, None]
                part *= scales[None]
                sums = bank[0].sum(0, dtype=np.int32).astype(np.float32) * scales
                part += offset[:, None] * sums[None]
                np.add(
                    expected[coordinate, :, first : first + 128],
                    part,
                    out=expected[coordinate, :, first : first + 128],
                )
    if transformed:
        delta = np.float32(0.5) * expected[1]
        expected = np.stack((expected[0] - delta, expected[0] + delta))
    expected += bias.float().cpu().numpy()[None, None]
    assert torch.equal(actual.cpu(), torch.from_numpy(expected).to(torch.bfloat16))
    if range_arithmetic == "reference":
        assert record["source_payload_sha256"] == baseline["source_payload_sha256"]
    else:
        assert record["range_observer_work"]["runtime_fp64_operations"] == 0
        assert record["range_observer_work"]["observed_values"] == values.numel()
    assert record["source_range_arithmetic"] == range_arithmetic
    assert record["weight_grid_sha256"] == baseline["weight_grid_sha256"]
    expected_low = 4 * (1 if bits[0] == bits[1] else 2)
    expected_high = 4 * (
        int(bits[0] == 9) if bits[0] == bits[1] else sum(b == 9 for b in bits)
    )
    assert record["executed_host_low_dot_calls"] == expected_low
    assert record["executed_host_high_dot_calls"] == expected_high
    assert len(calls) == expected_low + expected_high
    assert all(rhs == (256, 128) for _, rhs in calls)
    assert record["floating_mean_bypass"]
    assert len(record["floating_offset_metadata_sha256"]) == 64
    assert record["mean_bypass_work"]["correction_vectors"] == 0
    assert record["mean_bypass_work"]["replacing_affine_offset_vectors"] == 1024
    assert record["mean_bypass_work"]["extra_logical_header_bytes"] == 1024
