from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bounded_projection_refinement import weight_bank
from ltx_projection_quality import projection
from post_affine_control import encode as encode8
from unsigned_affine9 import encode as encode9


@pytest.mark.parametrize("bits", (8, 9))
def test_source_mean_bypass_multi_group_reference_and_unchanged_source_grid(bits):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.cuda.set_per_process_memory_fraction(0.5)
    rng = np.random.default_rng(6004)
    values = torch.from_numpy(
        (rng.standard_normal((2, 128, 512)) + 2).astype(np.float32)
    ).to("cuda", torch.bfloat16)
    weights = torch.from_numpy(rng.standard_normal((256, 512)).astype(np.float32)).to(
        "cuda", torch.bfloat16
    )
    bias = torch.from_numpy(rng.standard_normal(256).astype(np.float32)).to(
        "cuda", torch.bfloat16
    )
    _, baseline = projection(values, weights, bias, mode=f"a{bits}w8")
    actual, record = projection(values, weights, bias, mode=f"a{bits}w8-source-mean")
    raw, native_weights = values.float().cpu().numpy(), weights.float().cpu().numpy()
    expected = np.zeros((256, 256), np.float32)
    for group in range(2):
        chunk = raw[:, :, group * 256 : (group + 1) * 256]
        encoded = encode9(chunk) if bits == 9 else encode8(chunk, mode="zero-point8")
        # Independent dense integer dot, independently derived row-mean residual.
        residual = np.subtract(
            chunk.mean(-1, dtype=np.float32),
            np.multiply(
                encoded.codes.sum(-1, dtype=np.int32).astype(np.float32)
                / np.float32(256)
                + encoded.centers.astype(np.float32),
                encoded.steps,
                dtype=np.float32,
            ),
            dtype=np.float32,
        ).reshape(256, 1)
        codes = encoded.codes.reshape(256, 256).astype(
            np.int64
        ) + encoded.centers.reshape(256, 1)
        for first in (0, 128):
            bank, scales = weight_bank(
                native_weights[first : first + 128, group * 256 : (group + 1) * 256]
            )
            dot = codes @ bank[0].astype(np.int64)
            base = np.multiply(
                dot.astype(np.float32), encoded.steps.reshape(256, 1), dtype=np.float32
            )
            base = np.multiply(base, scales[None], dtype=np.float32)
            weight_sum = bank[0].sum(0, dtype=np.int32).astype(np.float32) * scales
            corrected = base + residual * weight_sum[None]
            np.add(
                expected[:, first : first + 128],
                corrected,
                out=expected[:, first : first + 128],
            )
    expected += bias.float().cpu().numpy()[None]
    assert torch.equal(
        actual.cpu(), torch.from_numpy(expected.reshape(2, 128, 256)).to(torch.bfloat16)
    )
    for name in (
        "source_payload_sha256",
        "weight_grid_sha256",
        "executed_host_low_dot_calls",
        "executed_host_high_dot_calls",
    ):
        assert record[name] == baseline[name]
    assert record["source_mean_bypass"]
    assert record["mean_bypass_work"]["source_rows"] == 512
    assert record["mean_bypass_work"]["correction_vectors"] == 1024
    assert record["mean_bypass_work"]["additional_matrix_products"] == 0
