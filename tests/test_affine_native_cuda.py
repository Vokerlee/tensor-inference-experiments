"""Explicit native matrix/source backends must preserve complete affine results."""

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
from two_tap_temporal import direct_group
from winograd_streaming import use_product_backend


LIBRARY = os.environ.get("TIE_GATHER_LIBRARY")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not LIBRARY,
    reason="CUDA and explicit TIE_GATHER_LIBRARY adapter required",
)


@pytest.fixture(scope="module", autouse=True)
def arithmetic_contract():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


@pytest.mark.parametrize("block", [128, 256])
@pytest.mark.parametrize("kind", ["positive", "wider"])
@torch.inference_mode()
def test_native_fp32_affine_products_and_vector_corrections(block, kind):
    generator = torch.Generator().manual_seed(60673)
    q = torch.randint(
        0, 128, (4, 9, block), generator=generator, dtype=torch.int8
    ).cuda()
    e = torch.zeros(4, 9, 1, dtype=torch.int32, device="cuda")
    w = torch.randint(
        20, 64, (3, block, 17), generator=generator, dtype=torch.int8
    ).cuda()
    if kind == "wider":
        q.fill_(120)
        e[1] = 1
        e[3] = 1
        w = torch.randint(
            -7, 8, (3, block, 17), generator=generator, dtype=torch.int8
        ).cuda()
    we = torch.zeros(1, 17, dtype=torch.int32, device="cuda")
    prepared = prepare(w, we, block)
    with use_product_backend("torch"):
        expected, _ = direct_group(q, e[:, :, 0], w, we[0])
    with use_product_backend("engine", LIBRARY):
        actual, stats = evaluate(q, e, prepared)
        forced, _ = evaluate(q, e, prepared, force_direct=True)
    assert torch.equal(actual, expected)
    assert torch.equal(forced, expected)
    assert stats["affine_selected_rows"] > 0


@torch.inference_mode()
def test_native_encoder_receiver_and_matrix_product_in_complete_convolution():
    generator = torch.Generator().manual_seed(60674)
    source = functional.pad(
        torch.rand(1, 32, 3, 4, 5, generator=generator).bfloat16().cuda(),
        (1, 1, 1, 1, 2, 0),
    )
    weight = torch.randn(129, 32, 3, 3, 3, generator=generator).bfloat16().cuda()
    options = dict(
        bits=8,
        tile_batch=7,
        zero_aware=True,
        source_codec="continuation9",
        source_placement="producer",
        source_header_format="class12",
        producer_maximum_group=128,
    )
    affine = prepare_convolution(weight, order="tap-major", algorithm="affine")
    direct = prepare_convolution(weight, order="tap-major", algorithm="two-tap")
    with use_source_encoder_backend("torch"), use_source_receiver_backend(
        "torch"
    ), use_product_backend("torch"):
        expected, _ = convolution(source, direct, force_direct=True, **options)
    with use_source_encoder_backend("engine", LIBRARY), use_source_receiver_backend(
        "engine", LIBRARY
    ), use_product_backend("engine", LIBRARY):
        actual, stats = convolution(source, affine, **options)
    assert torch.equal(actual, expected)
    assert stats["producer_encoder_backend"] == "engine"
    assert stats["producer_receiver_backend"] == "engine"
