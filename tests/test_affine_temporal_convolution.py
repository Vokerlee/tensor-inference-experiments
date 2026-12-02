"""Whole convolution checks include K/N padding, bias, tails and source codecs."""

from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from temporal_convolution import convolution, prepare


@pytest.mark.parametrize("time", [1, 2, 3])
def test_fp32_output_matches_direct_with_partial_k_n_and_native_tail(time):
    generator = torch.Generator().manual_seed(60671)
    source = torch.rand(1, 32, time, 4, 5, generator=generator).bfloat16().float()
    padded = functional.pad(source, (1, 1, 1, 1, 2, 0))
    weight = torch.randn(129, 32, 3, 3, 3, generator=generator).bfloat16()
    bias = torch.randn(129, generator=generator)
    affine = prepare(weight, order="tap-major", algorithm="affine")
    direct = prepare(weight, order="tap-major", algorithm="two-tap")
    expected, _ = convolution(
        padded, direct, bias, bits=8, tile_batch=3, zero_aware=True, force_direct=True
    )
    actual, stats = convolution(
        padded, affine, bias, bits=8, tile_batch=3, zero_aware=True
    )
    assert torch.equal(actual, expected)
    assert actual.dtype == torch.float32
    gated, rejected = convolution(
        padded,
        affine,
        bias,
        bits=8,
        tile_batch=3,
        zero_aware=True,
        affine_setup_budget_vectors=10**9,
    )
    assert torch.equal(gated, expected)
    assert rejected["affine_selected_rows"] == 0
    assert (
        stats["source_plan_row_k_groups"] == (time // 2) * 20 * 2
    )  # shared across two N windows
    with pytest.raises(ValueError):
        convolution(
            padded,
            affine,
            bits=8,
            zero_aware=True,
            affine_vector_update_cost=float("nan"),
        )


def test_producer_continuation_cells_keep_complete_convolution_values():
    generator = torch.Generator().manual_seed(60672)
    source = functional.pad(
        torch.rand(1, 32, 3, 4, 5, generator=generator).bfloat16(), (1, 1, 1, 1, 2, 0)
    )
    weight = torch.randn(17, 32, 3, 3, 3, generator=generator).bfloat16()
    options = dict(
        bits=8,
        tile_batch=7,
        zero_aware=True,
        source_codec="continuation9",
        source_placement="producer",
        source_header_format="class12",
        producer_maximum_group=128,
    )
    affine = prepare(weight, order="tap-major", algorithm="affine")
    direct = prepare(weight, order="tap-major", algorithm="two-tap")
    expected, _ = convolution(source, direct, force_direct=True, **options)
    actual, stats = convolution(source, affine, **options)
    assert torch.equal(actual, expected)
    assert stats["producer_source_values"] == 1 * 32 * 5 * 6 * 7


def test_full_int8_weight_integer_epilogue_with_bias_padding_and_odd_tail():
    generator = torch.Generator().manual_seed(60694)
    source = functional.pad(
        torch.rand(1, 32, 5, 4, 5, generator=generator).bfloat16().float(),
        (1, 1, 1, 1, 2, 0),
    )
    # Positive W8 codes exceed63 while their transformed per-column spans fit
    # INT8 after recentering, so this fixture must exercise the new epilogue.
    weight = (1 + 0.5 * torch.rand(129, 32, 3, 3, 3, generator=generator)).bfloat16()
    bias = torch.randn(129, generator=generator)
    prepared = prepare(weight, bits=8, order="tap-major", algorithm="affine")
    options = dict(bits=8, tile_batch=7, zero_aware=True)
    expected, _ = convolution(source, prepared, bias, force_direct=True, **options)
    actual, stats = convolution(
        source, prepared, bias, affine_epilogue="int32", **options
    )
    assert torch.equal(actual, expected)
    assert stats["affine_epilogue"] == "int32"
    assert stats["integer_epilogue_rows"] > 0
    assert (
        stats["integer_core_conversion_values"]
        == 2 * stats["integer_output_conversion_values"]
    )
    with pytest.raises(ValueError):
        convolution(source, prepared, affine_epilogue="unknown", **options)
