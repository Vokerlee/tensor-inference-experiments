from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from post_affine_control import encode, multiply, weight_sums
from post_control_batch_dots import affine


@pytest.mark.parametrize("channels,outputs", ((8, 1), (32, 127), (256, 128)))
def test_affine_matches_old_integer_and_source_first_retirement(channels, outputs):
    torch.set_num_threads(2)
    rng = np.random.default_rng(channels)
    values = rng.normal(3, 5, (1, 17, channels)).astype(np.float32)
    values[0, 0] = 0
    values[0, 1] = 2
    values[0, 2] = -3
    weights = rng.integers(-127, 128, (1, channels, outputs), dtype=np.int16).astype(
        np.int8
    )
    source = encode(values, mode="zero-point8")
    expected, _, integer, sums, counts = multiply(source, weights)
    scales = rng.uniform(0.1, 2, outputs).astype(np.float32)
    result = affine(
        source.codes[0], source.centers[0], source.steps[0], weights[0], scales, sums[0]
    )
    np.testing.assert_array_equal(result.integer, integer[0])
    np.testing.assert_array_equal(
        result.partial.view(np.uint32), (expected[0] * scales[None]).view(np.uint32)
    )
    for key in (
        "correction_vectors",
        "padded_correction_components",
        "once_per_context_weight_sum_read_bytes",
    ):
        assert result.work[key] == counts[key]


def test_zero_codes_do_not_suppress_nonzero_center_correction():
    codes = np.zeros((2, 256), np.int8)
    centers = np.array([0, 128], np.int16)
    weights = np.full((256, 128), 127, np.int8)
    sums = weight_sums(weights[None])[0]
    result = affine(
        codes, centers, np.ones(2, np.float32), weights, np.ones(128, np.float32), sums
    )
    assert result.work["issued_vectors"] == 0
    assert result.work["correction_vectors"] == 1
    assert np.all(result.integer[0] == 0)
    assert np.all(result.integer[1] == 4161536)


@pytest.mark.parametrize("q,c,w", ((127, 128, 127), (-128, -127, -127)))
def test_extreme_corrected_product_and_fp32_vector_epilogue_are_exact(q, c, w):
    codes = np.full((1, 256), q, np.int8)
    centers = np.array([c], np.int16)
    weights = np.full((256, 128), w, np.int8)
    sums = weight_sums(weights[None])[0]
    result = affine(
        codes, centers, np.ones(1, np.float32), weights, np.ones(128, np.float32), sums
    )
    expected = (codes.astype(np.float64) + c) @ weights.astype(np.float64)
    np.testing.assert_array_equal(result.integer, expected)
    vector_graph = (codes.astype(np.float64) @ weights.astype(np.float64)).astype(
        np.float32
    ) + np.float32(c) * sums.astype(np.float32)
    np.testing.assert_array_equal(
        result.partial.view(np.uint32), vector_graph.view(np.uint32)
    )


def test_zero_weight_panel_has_no_array_or_correction_work():
    codes = np.ones((3, 32), np.int8)
    weights = np.zeros((32, 4), np.int8)
    result = affine(
        codes,
        np.ones(3, np.int16),
        np.ones(3, np.float32),
        weights,
        np.ones(4, np.float32),
        np.zeros(4, np.int16),
    )
    assert result.work["issued_vectors"] == result.work["correction_vectors"] == 0
    assert not result.partial.any()


def test_sparse_refinement_matches_original_executed_vector_correction():
    from activation_high_correction import multiply as old_multiply
    from opportunistic_precision import select_refinement
    from post_control_batch_dots import sparse_refinement
    from winograd_precision_control import encode as symmetric

    rng = np.random.default_rng(42)
    values = rng.normal(size=(1, 37, 256)).astype(np.float32)
    values[0, :4] = 0
    values[0, 4:, 0] = 100
    source = select_refinement(symmetric(values, 8), symmetric(values, 9), threshold=8)
    assert 0 < source.statistics["refined_rows"] < 37
    weights = rng.integers(-127, 128, (1, 256, 127), dtype=np.int16).astype(np.int8)
    expected, work = old_multiply(source.codes, weights, threshold=8)
    scales = rng.uniform(0.1, 2, 127).astype(np.float32)
    result = sparse_refinement(source.codes[0], source.steps[0], weights[0], scales)
    oracle = (expected[0] * source.steps[0, :, None]) * scales[None]
    np.testing.assert_array_equal(
        result.partial.view(np.uint32), oracle.view(np.uint32)
    )
    for key in (
        "issued_vectors",
        "sparse_correction_vectors",
        "padded_vector_correction_steps",
        "rhs_row_read_bytes",
    ):
        assert result.work[key] == work[key]


def test_sparse_refinement_rejects_unselected_dense_high_row():
    from post_control_batch_dots import sparse_refinement

    with pytest.raises(ValueError, match="degree"):
        sparse_refinement(
            np.full((1, 32), 255, np.int32),
            np.ones(1, np.float32),
            np.ones((32, 1), np.int8),
            np.ones(1, np.float32),
        )
