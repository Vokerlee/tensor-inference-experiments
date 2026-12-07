from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bounded_projection_refinement import weight_bank
from cuda_affine_group import prepare, product
from current_mean_correction import correct, source_means, weight_means
from post_affine_control import encode


def test_joint_current_mean_repair_recovers_constant_weight_projection():
    rng = np.random.default_rng(907)
    values = (rng.standard_normal((1, 128, 256)) + 2).astype(np.float32)
    weights = np.full((128, 256), 0.25, np.float32)
    bank, scales = weight_bank(weights)
    source = encode(values, mode="zero-point8")
    _, base = product(prepare(source, device="cpu"), bank[0], scales)
    repaired = correct(
        base,
        source_means(values, source),
        weight_means(weights, bank[0], scales),
        mode="joint",
    ).numpy()
    expected = values[0].astype(np.float64) @ weights.astype(np.float64).T
    assert np.linalg.norm(repaired - expected) < 0.1 * np.linalg.norm(
        base.numpy() - expected
    )
    assert np.abs(repaired - expected).max() < 5e-5


def test_exact_weight_grid_and_zero_source_do_not_create_corrections():
    weights = np.tile(np.arange(-128, 128, dtype=np.float32), (128, 1)) * 0.125
    # Use a symmetric representable maximum so the containing scale is exact.
    weights[:, 0] = -127 * 0.125
    bank, scales = weight_bank(weights)
    metadata = weight_means(weights, bank[0], scales)
    np.testing.assert_array_equal(metadata.difference, 0)
    values = np.zeros((1, 128, 256), np.float32)
    source = encode(values, mode="zero-point8")
    moments = source_means(values, source)
    for mode in ("source", "weight", "joint"):
        actual = correct(
            torch.zeros((128, 128), dtype=torch.float32), moments, metadata, mode=mode
        )
        assert torch.count_nonzero(actual) == 0
    with pytest.raises(ValueError, match="declared correction"):
        correct(actual, moments, metadata, mode="unknown")
