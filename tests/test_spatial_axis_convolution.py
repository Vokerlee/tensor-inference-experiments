"""Spatial mapping is independently checked, including borders and odd tails."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_axis_convolution import convolution, prepare


@pytest.mark.parametrize("shape,padding", [((2, 3, 5, 7), 1), ((1, 3, 6, 5), 0), ((1, 3, 1, 4), 1)])
def test_integer_grid_matches_independent_native_convolution(shape, padding):
    generator = torch.Generator().manual_seed(49731)
    source = torch.randint(-3, 4, shape, generator=generator).float()
    weight = torch.randint(-2, 3, (5, shape[1], 3, 3), generator=generator).float()
    expected = torch.nn.functional.conv2d(source, weight, padding=padding)
    actual, stats = convolution(source, prepare(weight), padding=padding, tile_batch=3)
    assert torch.equal(actual, expected)
    assert stats["unsplit_im2col_geometric_partial_vectors"] == expected.shape[0] * expected.shape[2] * expected.shape[3]


@pytest.mark.parametrize("minimum", [8, 7, 6])
def test_hybrid_retains_axis_direct_codes_and_full_outputs_across_k_n(minimum):
    generator = torch.Generator().manual_seed(49733)
    source = torch.randn(1, 87, 5, 3, generator=generator).bfloat16()
    weight = torch.randn(129, 87, 3, 3, generator=generator)
    old, baseline = convolution(source, prepare(weight, algorithm="full-f2"), minimum_bits=minimum, tile_batch=4)
    actual, stats = convolution(source, prepare(weight, algorithm="hybrid"), minimum_bits=minimum, tile_batch=4)
    direct, _ = convolution(source, prepare(weight, algorithm="hybrid"), minimum_bits=minimum,
                             tile_batch=4, force_direct=True)
    assert torch.equal(actual.view(torch.int16), old.view(torch.int16))
    assert torch.equal(actual.view(torch.int16), direct.view(torch.int16))
    assert stats["selected_precision_row_k_n_groups"] == baseline["selected_precision_row_k_n_groups"]
    assert stats["integer_partial_vectors"] <= baseline["integer_partial_vectors"]
    assert stats["axis_direct_geometric_partial_vectors"] == 1 * 3 * (2 * 6 + 3) * 2 * 2


def test_five_path_retains_fixed_a8_axis_result():
    generator = torch.Generator().manual_seed(49737)
    source = torch.randn(1, 32, 4, 5, generator=generator)
    weight = torch.randn(7, 32, 3, 3, generator=generator)
    actual, stats = convolution(source, prepare(weight), tile_batch=4)
    direct, _ = convolution(source, prepare(weight), tile_batch=4, force_direct=True)
    assert actual.numpy().tobytes() == direct.numpy().tobytes()
    assert stats["integer_partial_vectors"] <= stats["direct_reuse_partial_vectors"]
    rejected, limited = convolution(source, prepare(weight), tile_batch=4, five_setup_budget_vectors=10000)
    assert rejected.numpy().tobytes() == direct.numpy().tobytes()
    assert limited["selected_shared_weight_planes"] == 0
    assert limited["integer_partial_vectors"] == limited["direct_reuse_partial_vectors"]


@pytest.mark.parametrize("height", [1, 4, 5])
def test_exact_factor_paths_keep_a8_outputs_with_borders_k_n_and_tails(height):
    generator = torch.Generator().manual_seed(49831)
    source = torch.randn(1, 87, height, 3, generator=generator).bfloat16()
    weight = torch.randn(129, 87, 3, 3, generator=generator)
    actual, stats = convolution(source, prepare(weight, algorithm="factored"), tile_batch=4)
    direct, control = convolution(source, prepare(weight), tile_batch=4, force_direct=True)
    five, previous = convolution(source, prepare(weight), tile_batch=4)
    assert torch.equal(actual.view(torch.int16), direct.view(torch.int16))
    assert torch.equal(actual.view(torch.int16), five.view(torch.int16))
    assert stats["integer_partial_vectors"] <= previous["integer_partial_vectors"] <= control["integer_partial_vectors"]
    assert sum(stats["algorithm_row_k_n_groups"].values()) == 3 * ((height + 1) // 2) * 2 * 2


@pytest.mark.parametrize("format,limit", [("linear", 63), ("linear", 42), ("dyadic3", 63)])
def test_common_weight_scales_keep_matched_direct_outputs_across_k_n_and_odd_tail(format, limit):
    generator = torch.Generator().manual_seed(49881)
    source = torch.randn(1, 87, 5, 3, generator=generator).bfloat16()
    weight = torch.randn(129, 87, 3, 3, generator=generator)
    prepared = prepare(weight, algorithm="factored", weight_format=format, weight_limit=limit)
    actual, stats = convolution(source, prepared, tile_batch=4)
    direct, _ = convolution(source, prepared, tile_batch=4, force_direct=True)
    assert torch.equal(actual.view(torch.int16), direct.view(torch.int16))
    assert stats["post_scale_scalar_multiplications"] == 5 * 3 * 129 * 2
    assert stats["integer_partial_vectors"] <= stats["direct_reuse_partial_vectors"]
    if limit == 42:
        assert all(window.full.eligible.all() for window in prepared.windows)
