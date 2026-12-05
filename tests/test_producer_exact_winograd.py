from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from one_sided_post_precision import encode_limit
from producer_exact_winograd import (
    evaluate,
    execute_codes,
    prepare_source,
    reconcile_k,
    tile_major,
)
from producer_grid import GridWindows
from winograd_error_observer import restore_products
from winograd_precision_control import coefficients


def test_common_k_alignment_includes_both_producer_groups_and_ignores_padding():
    codes = torch.full((1, 384, 4, 4), 63, dtype=torch.int8)
    codes[:, 256:] = 0
    exponents = torch.zeros((1, 3, 4, 4), dtype=torch.int32)
    exponents[:, 0] = -30
    exponents[:, 1] = 30
    exponents[:, 2] = 1000
    aligned = reconcile_k(GridWindows(codes, exponents, 128))
    assert aligned.exponents.tolist() == [[24, 0]]
    assert not aligned.codes[:, :128].any()
    assert (aligned.codes[:, 128:256] == 63 * 64).all()
    assert not aligned.codes[:, 256:].any()
    assert aligned.statistics["source_values_changed_by_alignment"] == 128 * 16
    assert aligned.statistics["maximum_scale_spread"] == 60


@pytest.mark.parametrize("group", [32, 128, 256])
def test_alignment_matches_independent_integer_rounding_with_partial_k(group):
    rng = np.random.default_rng(group)
    channels = ((257 + group - 1) // group) * group
    codes = rng.integers(-127, 128, (2, channels, 4, 4), dtype=np.int8)
    exponents = rng.integers(-12, 13, (2, channels // group, 4, 4), dtype=np.int32)
    result = reconcile_k(
        GridWindows(torch.from_numpy(codes), torch.from_numpy(exponents), group)
    )
    expected = np.zeros(result.codes.shape, np.int64)
    refs = np.zeros(result.exponents.shape, np.int32)
    for row in range(2):
        for g, first in enumerate(range(0, channels, 256)):
            last = min(first + 256, channels)
            active_exponents = []
            for c in range(first, last, group):
                active = np.any(codes[row, c : c + group] != 0, axis=0)
                active_exponents.extend(exponents[row, c // group][active].tolist())
            reference = (
                max(min(active_exponents), max(active_exponents) - 6)
                if active_exponents
                else 0
            )
            refs[row, g] = reference
            for c in range(first, last):
                expected[row, c] = np.rint(
                    np.ldexp(
                        codes[row, c].astype(np.float64),
                        exponents[row, c // group] - reference,
                    )
                ).astype(np.int64)
    np.testing.assert_array_equal(result.exponents.numpy(), refs)
    np.testing.assert_array_equal(result.codes.numpy(), expected)


def test_transform_and_tile_order_match_unquantized_same_producer_codes():
    patches = np.random.default_rng(42).normal(size=(3, 256, 6, 6)).astype(np.float32)
    source = prepare_source(patches)
    assert source.statistics["source_values_changed_by_alignment"] == 0
    matrix = np.array(
        [[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], np.float64
    )
    reconstructed = source.grid.reconstructed().numpy().astype(np.float64)
    reference = np.concatenate(
        [
            reconstructed[:, :, y : y + 4, x : x + 4]
            for y, x in ((0, 0), (0, 2), (2, 0), (2, 2))
        ]
    )
    expected = (
        (matrix @ reference @ matrix.T).transpose(2, 3, 0, 1).reshape(16, 12, 256)
    )
    actual = np.ldexp(
        source.codes.astype(np.float64).reshape(16, 12, -1, 256),
        source.exponents[None, :, :, None],
    ).reshape(source.codes.shape)
    np.testing.assert_array_equal(actual, expected)


def test_executed_digits_match_floating_same_code_control_without_alignment_loss():
    rng = np.random.default_rng(35)
    patches = rng.normal(size=(2, 256, 6, 6)).astype(np.float32)
    weights = rng.normal(size=(5, 256, 3, 3)).astype(np.float32)
    bias = rng.normal(size=5).astype(np.float32)
    source = prepare_source(patches)
    assert source.statistics["source_values_changed_by_alignment"] == 0
    left, right = coefficients(source.grid.reconstructed().numpy(), weights)
    encoded = encode_limit(right.transpose(0, 2, 1), 127)
    product = (
        left.astype(np.float64) @ encoded.codes.transpose(0, 2, 1).astype(np.float64)
    ).astype(np.float32) * encoded.steps[:, None, :]
    expected = (
        restore_products(torch.from_numpy(product), 2).numpy()
        + bias[None, :, None, None]
    )
    actual, groups = evaluate(source, right, bias)
    np.testing.assert_array_equal(actual, expected)
    assert sum(g["issued_vectors"] for g in groups) > 0


def test_allzero_source_and_k_channel_tail_retire_bias_without_dots():
    source = prepare_source(np.zeros((2, 257, 6, 6), np.float32))
    right = np.ones((16, 257, 129), np.float32)
    bias = np.arange(129, dtype=np.float32)
    output, groups = evaluate(source, right, bias)
    np.testing.assert_array_equal(
        output, np.broadcast_to(bias[None, :, None, None], (2, 129, 4, 4))
    )
    assert len(groups) == 2 and not any(g["issued_vectors"] for g in groups)
    assert not source.exponents.any()


def test_explicit_region_to_tile_major_permutation_preserves_labels():
    values = np.arange(2 * 4 * 3, dtype=np.int32).reshape(8, 3)
    expected = np.stack(
        [values[[0, 4]], values[[1, 5]], values[[2, 6]], values[[3, 7]]]
    ).reshape(8, 3)
    np.testing.assert_array_equal(tile_major(values, 2), expected)


def test_unsupported_intermediate_overflow_is_rejected_before_inverse():
    codes = np.full((16, 4, 1), 32512, np.int32)
    exponents = np.full((16, 4, 1), 120, np.int32)
    weights = np.full((16, 1, 1), 1e-10, np.float32)
    with pytest.raises(ValueError, match="retirement"):
        execute_codes(codes, exponents, weights, None)
