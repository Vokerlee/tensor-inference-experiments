from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from post_affine_control import encode as affine, weight_sums
from range_carry_batch_dots import products
from range_carry_precision import multiply, select
from winograd_precision_control import encode


@pytest.mark.parametrize("threshold,gain", ((4, 1.0), (8, 1.0), (8, 1.5)))
def test_mixed_integer_products_match_old_executor_and_source_first_scales(
    threshold, gain
):
    torch.set_num_threads(2)
    rng = np.random.default_rng(312)
    values = rng.normal(size=(1, 43, 256)).astype(np.float32)
    values[0, :3] = 0
    values[0, 3:17, 0] = 100
    values[0, 3:17, 1] = -100
    values[0, 17:25] += 4
    choice = select(
        values,
        affine(values, mode="zero-point8"),
        encode(values, 9),
        threshold=threshold,
        gain=gain,
    )
    assert 0 < choice.refined.sum() < choice.refined.size
    weights = rng.integers(-127, 128, (1, 256, 127), dtype=np.int16).astype(np.int8)
    expected, integer, counts = multiply(choice, weights, threshold=threshold)
    scales = rng.uniform(0.01, 2, 127).astype(np.float32)
    result = products(
        choice.codes[0],
        choice.centers[0],
        choice.steps[0],
        weights[0],
        scales,
        weight_sums(weights)[0],
        threshold=threshold,
    )
    np.testing.assert_array_equal(result.integer, integer[0])
    np.testing.assert_array_equal(
        result.partial.view(np.uint32), (expected[0] * scales[None]).view(np.uint32)
    )
    for key in (
        "issued_vectors",
        "sparse_correction_vectors",
        "padded_vector_correction_steps",
        "rhs_row_read_bytes",
        "offset_correction_vectors",
        "offset_padded_components",
        "offset_uncached_sum_read_bytes",
        "offset_once_per_context_sum_read_bytes",
    ):
        assert result.work[key] == counts[key]


def test_zero_array_row_can_still_require_affine_correction():
    weights = np.ones((32, 128), np.int8)
    result = products(
        np.zeros((1, 32), np.int32),
        np.array([128], np.int16),
        np.ones(1, np.float32),
        weights,
        np.ones(128, np.float32),
        weight_sums(weights[None])[0],
        threshold=4,
    )
    assert (
        result.work["issued_vectors"] == 0
        and result.work["offset_correction_vectors"] == 1
    )
    assert np.all(result.integer == 4096)


def test_overlapping_affine_and_high_correction_is_rejected():
    with pytest.raises(ValueError, match="exclusive"):
        products(
            np.array([[255] * 8], np.int32),
            np.ones(1, np.int16),
            np.ones(1, np.float32),
            np.ones((8, 128), np.int8),
            np.ones(128, np.float32),
            np.full(128, 8, np.int16),
            threshold=8,
        )
