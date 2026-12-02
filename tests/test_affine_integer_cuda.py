"""Exercise full-W8 integer epilogues with explicit native CUDA backends."""

import os
from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from affine_temporal_execution import evaluate, prepare
from continuation_grid import use_source_encoder_backend, use_source_receiver_backend
from temporal_convolution import convolution, prepare as prepare_convolution
from winograd_streaming import use_product_backend


LIBRARY = os.environ.get("TIE_GATHER_LIBRARY")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not LIBRARY,
    reason="CUDA and explicit native library required",
)


@pytest.fixture(scope="module", autouse=True)
def arithmetic_contract():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


@torch.inference_mode()
def test_native_int32_epilogue_repairs_the_fp32_rounding_counterexample():
    source = torch.full((4, 1, 256), 127, dtype=torch.int8, device="cuda")
    source[2, 0, 0] = 126
    exponents = torch.zeros(4, 1, 1, dtype=torch.int32, device="cuda")
    weight = torch.full((3, 256, 1), 127, dtype=torch.int8, device="cuda")
    prepared = prepare(weight, torch.zeros(1, 1, dtype=torch.int32, device="cuda"))
    with use_product_backend("engine", LIBRARY):
        expected, _ = evaluate(source, exponents, prepared, force_direct=True)
        actual, stats = evaluate(source, exponents, prepared, epilogue="int32")
    assert torch.equal(actual, expected)
    assert actual[0, 0, 0] == 12_386_945
    assert stats["affine_selected_rows"] == 1
    assert stats["integer_core_conversion_values"] == 4


@pytest.mark.parametrize("block", [128, 256])
@torch.inference_mode()
def test_native_w8_multigroup_products_keep_direct_output(block):
    generator = torch.Generator().manual_seed(60695)
    source = torch.randint(
        0, 128, (4, 9, block * 2), generator=generator, dtype=torch.int8
    ).cuda()
    exponent = torch.zeros(4, 9, 2, dtype=torch.int32, device="cuda")
    weight = torch.randint(
        64, 128, (3, block * 2, 17), generator=generator, dtype=torch.int8
    ).cuda()
    prepared = prepare(
        weight, torch.zeros(2, 17, dtype=torch.int32, device="cuda"), block
    )
    with use_product_backend("engine", LIBRARY):
        expected, _ = evaluate(source, exponent, prepared, force_direct=True)
        actual, stats = evaluate(source, exponent, prepared, epilogue="int32")
    assert torch.equal(actual, expected)
    assert stats["affine_selected_rows"] > 0


@torch.inference_mode()
def test_native_producer_receiver_and_integer_epilogue_complete_convolution():
    generator = torch.Generator().manual_seed(60696)
    source = functional.pad(
        torch.rand(1, 32, 5, 4, 5, generator=generator).bfloat16().cuda(),
        (1, 1, 1, 1, 2, 0),
    )
    weight = (
        (1 + 0.5 * torch.rand(129, 32, 3, 3, 3, generator=generator)).bfloat16().cuda()
    )
    prepared = prepare_convolution(
        weight, bits=8, order="tap-major", algorithm="affine"
    )
    options = dict(
        bits=8,
        tile_batch=7,
        zero_aware=True,
        source_codec="continuation9",
        source_placement="producer",
        source_header_format="class12",
        producer_maximum_group=128,
    )
    with (
        use_product_backend("engine", LIBRARY),
        use_source_encoder_backend("engine", LIBRARY),
        use_source_receiver_backend("engine", LIBRARY),
    ):
        expected, _ = convolution(source, prepared, force_direct=True, **options)
        actual, stats = convolution(
            source, prepared, affine_epilogue="int32", **options
        )
    assert torch.equal(actual, expected)
    assert stats["integer_epilogue_rows"] > 0
    assert stats["producer_encoder_backend"] == "engine"
    assert stats["producer_receiver_backend"] == "engine"
