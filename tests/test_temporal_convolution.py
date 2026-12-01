"""Whole causal convolution covers singleton and odd tails without lookahead."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from causal_video_samples import padded_source
from temporal_convolution import convolution, prepare


@pytest.mark.parametrize("time", [1, 2, 5])
@pytest.mark.parametrize("order", ["channel-major", "tap-major"])
def test_integer_grid_matches_independent_native_convolution_with_tails(time, order):
    generator = torch.Generator().manual_seed(1531)
    source = torch.randint(-3, 4, (1, 3, time, 3, 5), generator=generator).float()
    weight = torch.randint(-2, 3, (5, 3, 3, 3, 3), generator=generator).float()
    padded = padded_source(source, None, (1, 1, 1, 1, 2, 0))
    expected = torch.nn.functional.conv3d(padded, weight)
    actual, stats = convolution(padded, prepare(weight, order=order), bits=7, tile_batch=4)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert stats["unpaired_output_frames"] == time % 2
    assert stats["k_order"] == order


def test_guarded_full_convolution_matches_direct_for_mixed_scales_and_multiple_k_groups():
    generator = torch.Generator().manual_seed(1537)
    source = torch.randn(1, 33, 4, 2, 3, generator=generator)
    weight = torch.randn(7, 33, 3, 3, 3, generator=generator)
    padded = padded_source(source, None, (1, 1, 1, 1, 2, 0))
    weights = prepare(weight, bits=6)
    actual, stats = convolution(padded, weights, bits=6, tile_batch=4)
    direct, _ = convolution(padded, weights, bits=6, tile_batch=4, force_direct=True)
    torch.testing.assert_close(actual, direct, rtol=0, atol=0)
    assert stats["fast_rows_k_n_groups"] > 0
    zero_aware, zero_stats = convolution(padded, weights, bits=6, tile_batch=4, zero_aware=True)
    torch.testing.assert_close(zero_aware, direct, rtol=0, atol=0)
    assert zero_stats["integer_partial_vectors"] <= stats["integer_partial_vectors"]
    zero_direct, _ = convolution(padded, weights, bits=6, tile_batch=4,
                                 zero_aware=True, force_direct=True)
    torch.testing.assert_close(zero_direct, direct, rtol=0, atol=0)


def test_adaptive_precision_preserves_selected_direct_result_and_keeps_native_singletons_int8():
    generator = torch.Generator().manual_seed(1553)
    source = torch.randn(1, 7, 5, 2, 3, generator=generator)
    weight = torch.randn(5, 7, 3, 3, 3, generator=generator)
    padded = padded_source(source, None, (1, 1, 1, 1, 2, 0))
    weights = prepare(weight, bits=6)
    arguments = dict(bits=8, tile_batch=4, zero_aware=True, adaptive_minimum_bits=6)
    actual, stats = convolution(padded, weights, **arguments)
    direct, _ = convolution(padded, weights, **arguments, force_direct=True)
    torch.testing.assert_close(actual, direct, rtol=0, atol=0)
    assert stats["selected_precision_row_k_n_groups"]["8-direct"] >= 6
    native_tail, _ = convolution(padded[:, :, -3:], weights, bits=8, zero_aware=True)
    torch.testing.assert_close(actual[:, :, -1:], native_tail, rtol=0, atol=0)


@pytest.mark.parametrize("minimum", [8, 7, 6])
def test_hybrid_preserves_existing_precision_and_full_convolution_with_multiple_n_and_tail(minimum):
    generator = torch.Generator().manual_seed(49729)
    source = torch.randn(1, 7, 5, 2, 3, generator=generator).bfloat16()
    weight = torch.randn(129, 7, 3, 3, 3, generator=generator)
    padded = padded_source(source, None, (1, 1, 1, 1, 2, 0))
    arguments = dict(bits=8, tile_batch=4, zero_aware=True, adaptive_minimum_bits=minimum)
    old, old_stats = convolution(padded, prepare(weight, order="tap-major"), **arguments)
    actual, stats = convolution(padded, prepare(weight, order="tap-major", algorithm="hybrid"), **arguments)
    assert torch.equal(actual.view(torch.int16), old.view(torch.int16))
    assert stats["selected_precision_row_k_n_groups"] == old_stats["selected_precision_row_k_n_groups"]
    assert stats["integer_partial_vectors"] <= old_stats["integer_partial_vectors"]
    assert stats["source_plan_row_k_groups"] == 2 * 6
    assert sum(stats["algorithm_row_k_n_groups"].values()) == 3 * 6 * 2


def test_shape_only_control_keeps_paired_precision_and_overrides_only_odd_tail():
    generator = torch.Generator().manual_seed(1559)
    source = torch.randn(1, 7, 3, 2, 3, generator=generator)
    weight = torch.randn(5, 7, 3, 3, 3, generator=generator)
    padded = padded_source(source, None, (1, 1, 1, 1, 2, 0))
    weights = prepare(weight, bits=7)
    mixed, _ = convolution(padded, weights, bits=7, singleton_bits=8, zero_aware=True)
    paired, _ = convolution(padded, weights, bits=7, zero_aware=True)
    tail, _ = convolution(padded[:, :, -3:], weights, bits=8, zero_aware=True)
    torch.testing.assert_close(mixed[:, :, :2], paired[:, :, :2], rtol=0, atol=0)
    torch.testing.assert_close(mixed[:, :, -1:], tail, rtol=0, atol=0)


def test_prepared_weights_control_matches_shape_only_when_all_weight_groups_are_eligible():
    generator = torch.Generator().manual_seed(1567)
    source = torch.randn(1, 7, 3, 2, 3, generator=generator)
    padded = padded_source(source, None, (1, 1, 1, 1, 2, 0))
    weights = prepare(torch.ones(5, 7, 3, 3, 3), bits=7)
    assert all(window.eligible.all() for window in weights.windows)
    actual, _ = convolution(padded, weights, bits=8, zero_aware=True,
                             adaptive_minimum_bits=7, headroom_policy="weights-only")
    expected, _ = convolution(padded, weights, bits=7, zero_aware=True, singleton_bits=8)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("boundary", ["containing", "nearest"])
def test_common_scale_reuses_source_headers_across_n_and_keeps_native_tail(boundary):
    generator = torch.Generator().manual_seed(1571)
    source = torch.randn(1, 7, 5, 2, 3, generator=generator)
    padded = padded_source(source, None, (1, 1, 1, 1, 2, 0))
    weights = prepare(torch.ones(129, 7, 3, 3, 3), bits=7)
    arguments = dict(bits=8, tile_batch=4, zero_aware=True, common_scale_spread=2,
                     common_scale_boundary=boundary)
    actual, stats = convolution(padded, weights, **arguments)
    direct, _ = convolution(padded, weights, **arguments, force_direct=True)
    torch.testing.assert_close(actual, direct, rtol=0, atol=0)
    assert stats["source_header_groups_reduced"] == 4 * 2 * 6
    assert stats["source_values_recoded"] == 4 * 2 * 6 * 256
    assert stats["activation_groups_observed"] == (4 * 2 + 3) * 6
    assert stats["fast_rows_k_n_groups"] > 0
    assert sum(stats["selected_precision_row_k_n_groups"].values()) == 3 * 6 * 2
    tail, _ = convolution(padded[:, :, -3:], weights, bits=8, zero_aware=True)
    torch.testing.assert_close(actual[:, :, -1:], tail, rtol=0, atol=0)


@pytest.mark.parametrize("header_format", ["bf16", "class12"])
def test_packed_continuation_cells_preserve_dynamic_outputs_and_precision_decisions(header_format):
    generator = torch.Generator().manual_seed(1613)
    source = torch.randn(1, 33, 5, 2, 3, generator=generator).bfloat16()
    padded = padded_source(source, None, (1, 1, 1, 1, 2, 0))
    weights = prepare(torch.randn(7, 33, 3, 3, 3, generator=generator), bits=7)
    arguments = dict(bits=8, tile_batch=4, zero_aware=True, adaptive_minimum_bits=6)
    original, old = convolution(padded, weights, **arguments)
    encoded, current = convolution(padded, weights, **arguments, source_codec="continuation9",
                                   source_header_format=header_format)
    torch.testing.assert_close(encoded, original, rtol=0, atol=0)
    for key in ("selected_precision_row_k_n_groups", "integer_partial_vectors", "fast_rows_k_n_groups"):
        assert old[key] == current[key]
    expected_ratio = .59375 if header_format == "bf16" else .5859375
    assert current["source_payload_bytes"] / current["source_bf16_bytes_equivalent"] == expected_ratio
    assert current["receiver_groups_from_headers"] == old["activation_groups_observed"]


@pytest.mark.parametrize("header_format", ["bf16", "class12"])
def test_plain_source_cells_use_smaller_payload_when_continuation_is_unnecessary(header_format):
    source = torch.ones(1, 7, 3, 2, 3, dtype=torch.bfloat16)
    padded = padded_source(source, None, (1, 1, 1, 1, 2, 0))
    weights = prepare(torch.ones(7, 7, 3, 3, 3))
    arguments = dict(bits=8, zero_aware=True, adaptive_minimum_bits=7)
    actual, stats = convolution(padded, weights, **arguments, source_codec="cells8",
                                source_header_format=header_format)
    expected, _ = convolution(padded, weights, **arguments)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    expected_ratio = .53125 if header_format == "bf16" else .5234375
    assert stats["source_payload_bytes"] / stats["source_bf16_bytes_equivalent"] == expected_ratio


def test_early_source_encoding_preserves_matched_tap_major_dynamic_convolution():
    generator = torch.Generator().manual_seed(1627)
    source = torch.randn(1, 48, 5, 3, 4, generator=generator).bfloat16()
    padded = padded_source(source, None, (1, 1, 1, 1, 2, 0))
    weights = prepare(torch.randn(7, 48, 3, 3, 3, generator=generator), order="tap-major")
    args = dict(bits=8, tile_batch=5, zero_aware=True, adaptive_minimum_bits=6)
    late, original = convolution(padded, weights, **args)
    early, current = convolution(padded, weights, **args, source_codec="continuation9",
                                  source_header_format="class12", source_placement="producer",
                                  producer_pixel_batch=14)
    torch.testing.assert_close(early, late, rtol=0, atol=0)
    for field in ("selected_precision_row_k_n_groups", "integer_partial_vectors", "fast_rows_k_n_groups"):
        assert current[field] == original[field]
    assert current["source_values_max_observed"] == padded.numel()
    assert current["source_values_max_observed"] < 11 * 12 * 2 * 256  # even one shared late max pass
    assert current["source_payload_bytes"] / current["source_bf16_bytes_equivalent"] == .609375
    assert current["source_encoding_placement"] == "producer"


@pytest.mark.parametrize("codec", ["continuation9", "cells8"])
def test_header_only_source_controller_preserves_selected_direct_with_cache_and_n_tail(codec):
    generator = torch.Generator().manual_seed(20261202)
    source = torch.randn(1, 48, 3, 2, 3, generator=generator).bfloat16()
    cache = torch.randn(1, 48, 2, 2, 3, generator=generator).bfloat16()
    padded = padded_source(source, cache, (1, 1, 1, 1, 2, 0))
    weights = prepare(torch.randn(129, 48, 3, 3, 3, generator=generator), bits=6, order="tap-major")
    arguments = dict(bits=8, tile_batch=4, zero_aware=True, header_source_spread=2,
                     source_codec=codec, source_header_format="class12", source_placement="producer",
                     producer_maximum_group=256)
    actual, stats = convolution(padded, weights, **arguments)
    direct, control = convolution(padded, weights, force_direct=True, **arguments)
    torch.testing.assert_close(actual, direct, rtol=0, atol=0)
    assert stats["fast_rows_k_n_groups"] > 0
    assert stats["integer_partial_vectors"] < control["integer_partial_vectors"]
    assert stats["source_header_plan_groups"] == 12
    assert stats["receiver_groups_from_headers"] == 4 * 6 * 2 * 2 + 3 * 6 * 2
    assert stats["selected_precision_row_k_n_groups"]["header7-fast"] == stats["fast_rows_k_n_groups"]


def test_five_product_convolution_matches_original_a8_with_cache_and_n_tail():
    generator = torch.Generator().manual_seed(20261204)
    source = torch.randn(1, 48, 3, 2, 3, generator=generator).bfloat16()
    cache = torch.randn(1, 48, 2, 2, 3, generator=generator).bfloat16()
    padded = padded_source(source, cache, (1, 1, 1, 1, 2, 0))
    raw_weights = torch.randn(129, 48, 3, 3, 3, generator=generator)
    ordinary = prepare(raw_weights, bits=7, order="tap-major")
    alternative = prepare(raw_weights, bits=7, order="tap-major", algorithm="two-tap")
    options = dict(bits=8, tile_batch=4, zero_aware=True)
    expected, _ = convolution(padded, ordinary, force_direct=True, **options)
    actual, stats = convolution(padded, alternative, **options)
    direct, control = convolution(padded, alternative, force_direct=True, **options)
    assert actual.float().numpy().tobytes() == expected.float().numpy().tobytes() == direct.float().numpy().tobytes()
    assert stats["source_plan_row_k_groups"] == 12
    assert stats["integer_partial_vectors"] <= control["integer_partial_vectors"]
    assert control["integer_partial_vectors"] == stats["direct_reuse_partial_vectors"]
