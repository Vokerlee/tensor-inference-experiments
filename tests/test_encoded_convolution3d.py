"""Encoded frame/tail paths agree with independent common-region controls."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from convolution3d_runtime import encode_source, inverse, multiply
from encoded_convolution3d import convolution, prepare, spatial


def operands():
    rng = np.random.default_rng(74491)
    weight = torch.from_numpy(
        rng.integers(-2, 3, size=(5, 3, 3, 3, 3)).astype(np.float32)
    )
    source = torch.from_numpy(
        rng.integers(-3, 4, size=(2, 3, 4, 6, 6)).astype(np.float32)
    )
    return source, weight


@pytest.mark.parametrize("kind", ["spatial-f2", "spatial-sfc46"])
def test_single_frame_matches_existing_two_frame_spatial_control(kind):
    source, weight = operands()
    plan = prepare(weight, kind)
    state = encode_source(source, plan.primary)
    products, common_work = multiply(state, plan.primary)
    expected = inverse(products, plan.primary, 2)
    pieces = []
    vectors = 0
    for time in range(2):
        output, work, _ = spatial(source[:, :, time : time + 3], plan.primary)
        pieces.append(output)
        vectors += work["integer_partial_vectors"]
    actual = torch.cat(pieces, dim=2)
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-5)
    assert vectors == common_work["integer_partial_vectors"]


def test_paired_convolution_matches_core_and_odd_tail_matches_spatial_fallback():
    source, weight = operands()
    plan = prepare(weight, "temporal-f2-spatial-sfc46")
    bias = torch.arange(5).float() / 4
    state = encode_source(source, plan.primary)
    products, work = multiply(state, plan.primary)
    expected = inverse(products, plan.primary, 2) + bias[None, :, None, None, None]
    actual, stats = convolution(source, plan, bias, tile_batch=2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert stats["integer_partial_vectors"] == work["integer_partial_vectors"]
    assert stats["tail_integer_partial_vectors"] == 0
    extended = torch.cat((source, source[:, :, :1]), dim=2)
    actual, stats = convolution(extended, plan, bias, tile_batch=2)
    tail, tail_work, _ = spatial(extended[:, :, -3:], plan.tail)
    tail = tail + bias[None, :, None, None, None]
    torch.testing.assert_close(actual[:, :, -1:], tail, rtol=0, atol=0)
    assert stats["temporal_tail_frames"] == 1
    assert stats["tail_integer_partial_vectors"] == tail_work["integer_partial_vectors"]
    assert (
        stats["prepared_weight_code_bytes"]
        == plan.primary.weights.codes.numel() + plan.tail.weights.codes.numel()
    )


def test_spatial_whole_convolution_preserves_storage_dtype_and_counts_tails():
    source, weight = operands()
    source = source[:, :, :3, :5, :5].bfloat16()
    plan = prepare(weight, "spatial-sfc46")
    actual, stats = convolution(source, plan, padding=(1, 1, 1), tile_batch=3)
    assert actual.dtype == torch.bfloat16 and actual.shape == (2, 5, 3, 5, 5)
    assert stats["paired_regions"] == 0 and stats["single_frame_regions"] == 24
    assert stats["spatial_padded_output_scalars"] == 2 * 5 * 3 * (8 * 8 - 5 * 5)
    assert stats["integer_partial_vectors"] == 24 * 46
    assert stats["maximum_patch_batch"] <= 3
    assert (
        stats["maximum_padded_transformed_source_bytes"]
        > stats["maximum_encoded_source_bytes"]
    )
    with pytest.raises(ValueError):
        convolution(source, plan, inverse_graph="temporal-factorized")
    with pytest.raises(ValueError):
        spatial(source[:, :1], plan.primary)
