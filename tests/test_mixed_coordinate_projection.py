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


@pytest.mark.parametrize("mode", ("d4d-a9w8", "d4d-m9d8w8", "d4d-m8d9w8"))
def test_multi_K_multi_panel_coordinates_keep_separate_integer_grids_and_bias(mode):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.cuda.set_per_process_memory_fraction(0.5)
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = np.random.default_rng(692)
    values = torch.from_numpy(rng.standard_normal((2, 128, 512)).astype(np.float32)).to(
        "cuda", torch.bfloat16
    )
    weights = torch.from_numpy(rng.standard_normal((256, 512)).astype(np.float32)).to(
        "cuda", torch.bfloat16
    )
    bias = torch.from_numpy(rng.standard_normal(256).astype(np.float32)).to(
        "cuda", torch.bfloat16
    )
    actual, record = projection(values, weights, bias, mode=mode)
    raw = values.float().cpu().numpy()
    transformed = np.stack((np.float32(0.5) * (raw[1] + raw[0]), raw[1] - raw[0]))
    native_weights = weights.float().cpu().numpy()
    outputs = np.zeros((2, 128, 256), np.float32)
    for group in range(2):
        for coordinate, bits in enumerate(MODE_BITS[mode]):
            chunk = transformed[
                coordinate : coordinate + 1, :, group * 256 : (group + 1) * 256
            ]
            source = encode9(chunk) if bits == 9 else encode8(chunk, mode="zero-point8")
            for first in (0, 128):
                bank, scale = weight_bank(
                    native_weights[first : first + 128, group * 256 : (group + 1) * 256]
                )
                exact = (
                    source.codes[0].astype(np.int64) + source.centers[0, :, None]
                ) @ bank[0].astype(np.int64)
                result = np.multiply(
                    exact.astype(np.float32), source.steps[0, :, None], dtype=np.float32
                )
                result = np.multiply(result, scale[None], dtype=np.float32)
                np.add(
                    outputs[coordinate, :, first : first + 128],
                    result,
                    out=outputs[coordinate, :, first : first + 128],
                )
    half_delta = np.multiply(outputs[1], np.float32(0.5), dtype=np.float32)
    expected = np.stack((outputs[0] - half_delta, outputs[0] + half_delta))
    expected = np.add(
        expected, bias.float().cpu().numpy()[None, None], dtype=np.float32
    )
    assert torch.equal(actual.cpu(), torch.from_numpy(expected).to(torch.bfloat16))
    assert record["coordinate_activation_bits"] == list(MODE_BITS[mode])
    assert record["executed_host_low_dot_row_vectors"] == 2 * 2 * 256
    assert record["executed_host_high_dot_row_vectors"] == 2 * 2 * 128 * sum(
        b == 9 for b in MODE_BITS[mode]
    )
    assert len(record["affine_work"]["alternatives"]) == 16
