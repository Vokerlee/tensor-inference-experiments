from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bounded_projection_refinement import weight_bank
from floating_mean_bypass import encode, product
from post_affine_control import encode as encode8
from unsigned_affine9 import encode as encode9


@pytest.mark.parametrize("bits", (8, 9))
@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_folded_mean_preserves_centroid_and_matches_independent_group_dot(bits, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.5)
    rng = np.random.default_rng(814)
    values = (rng.standard_normal((2, 128, 256)) + 3).astype(np.float32)
    values[:, -1] = 0
    source = encode9(values) if bits == 9 else encode8(values, mode="zero-point8")
    folded = encode(values, source, device=device)
    bank, scales = weight_bank(rng.standard_normal((128, 256)).astype(np.float32))
    integer, actual = product(folded, bank[0], scales)
    codes = source.codes.reshape(256, 256).astype(np.int64) - (128 if bits == 9 else 0)
    exact = codes @ bank[0].astype(np.int64)
    np.testing.assert_array_equal(integer.cpu().numpy(), exact)
    expected = exact.astype(np.float32) * source.steps.reshape(256, 1)
    expected *= scales[None]
    sums = bank[0].sum(0, dtype=np.int32).astype(np.float32) * scales
    expected += folded.offset.reshape(256, 1) * sums[None]
    np.testing.assert_array_equal(
        actual.cpu().numpy().view(np.uint32), expected.view(np.uint32)
    )
    reconstructed = codes.astype(np.float64) * source.steps.reshape(
        256, 1
    ) + folded.offset.reshape(256, 1)
    np.testing.assert_allclose(
        reconstructed.mean(-1), values.mean(-1).ravel(), atol=5e-7, rtol=0
    )
    np.testing.assert_array_equal(actual.cpu().numpy().reshape(2, 128, 128)[:, -1], 0)
