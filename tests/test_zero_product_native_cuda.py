"""Native integer-valued BF16 products remain byte exact after row selection."""

import os
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from winograd_streaming import product, use_product_backend
from zero_product_rows import elide_zero_rows

LIBRARY = os.environ.get("TIE_GATHER_LIBRARY")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not LIBRARY,
    reason="CUDA and explicit TIE_GATHER_LIBRARY required",
)


@pytest.mark.parametrize("block", [128, 256])
@torch.inference_mode()
def test_native_zero_rows_and_partial_n_preserve_all_output_bytes(block):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    generator = torch.Generator().manual_seed(60721)
    lhs = torch.randint(-127, 128, (3, 5, block), generator=generator).bfloat16().cuda()
    rhs = (
        torch.randint(-127, 128, (3, block, 129), generator=generator).bfloat16().cuda()
    )
    lhs[0, 1::2] = 0
    lhs[1] = 0
    with use_product_backend("engine", LIBRARY):
        expected = product(lhs, rhs)
        with elide_zero_rows() as counts:
            actual = product(lhs, rhs)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert counts["dense_row_n128_windows"] == 30
    assert counts["selected_row_n128_windows"] == 16
    assert counts["selected_weight_planes"] == 2
