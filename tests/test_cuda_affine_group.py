from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cuda_affine_group import prepare, product
from post_affine_control import encode as encode8
from unsigned_affine9 import encode as encode9


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("bits", (8, 9))
def test_integer_return_and_separate_fp32_scales_match_independent_dense_oracle(
    device, bits
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.5)
    rng = np.random.default_rng(763)
    values = rng.standard_normal((2, 128, 256)).astype(np.float32)
    values[:, 0] = 0
    values[:, 1] = -3
    values[:, 2] = 4
    source = encode9(values) if bits == 9 else encode8(values, mode="zero-point8")
    weights = rng.integers(-128, 128, (256, 128), dtype=np.int16).astype(np.int8)
    weights[:, :2] = [-128, 127]
    steps = np.linspace(0.001, 0.1, 128, dtype=np.float32)
    expected = (
        source.codes.reshape(-1, 256).astype(np.int64) + source.centers.reshape(-1, 1)
    ) @ weights.astype(np.int64)
    raw, actual = product(prepare(source, device=device), weights, steps)
    np.testing.assert_array_equal(raw.cpu().numpy(), expected.astype(np.float32))
    scaled = np.multiply(
        expected.astype(np.float32), source.steps.reshape(-1, 1), dtype=np.float32
    )
    scaled = np.multiply(scaled, steps[None], dtype=np.float32)
    np.testing.assert_array_equal(
        actual.cpu().numpy().view(np.uint32), scaled.view(np.uint32)
    )


def test_bank_contract_rejects_an_unaligned_rhs():
    source = encode9(np.zeros((1, 8, 256), np.float32))
    with pytest.raises(ValueError, match="column scales"):
        product(
            prepare(source, device="cpu"),
            np.zeros((256, 7), np.int8),
            np.ones(7, np.float32),
        )


def test_unbounded_centers_cannot_break_exact_integer_return_contract():
    from dataclasses import replace

    source = encode9(np.zeros((1, 8, 256), np.float32))
    with pytest.raises(ValueError, match="unsigned9"):
        prepare(replace(source, centers=np.full((1, 8), 32767, np.int16)), device="cpu")
