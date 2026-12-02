"""Native streamed receiving products preserve work and the inverse error bound."""

import os
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import streamed_bilinear_receiver as streamed
from shared_encoded_products import multiply as dense
from test_streamed_bilinear_receiver import exact_inverse, fixture
from winograd_streaming import use_product_backend
from zero_product_rows import elide_zero_rows

LIBRARY = os.environ.get("TIE_GATHER_LIBRARY")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not LIBRARY,
    reason="CUDA and explicit strict TIE_GATHER_LIBRARY required",
)


@pytest.mark.parametrize(
    "mask,fallback",
    [
        ([False, False, False], False),
        ([True, True, True], False),
        ([True, False, True], True),
        ([False] * 128, False),
    ],
)
@torch.inference_mode()
def test_native_plane_n_panels_and_bounded_streamed_inverse(mask, fallback):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    args, shared, plan = fixture(mask, fallback=fallback, device="cuda")
    with use_product_backend("engine", LIBRARY):
        with elide_zero_rows() as before:
            products, _, trace = dense(*args, shared)
        with elide_zero_rows() as after:
            result, work, current = streamed.multiply(*args, plan)
    for actual, expected, inverse in zip(result, products, plan.inverses):
        exact, magnitude = exact_inverse(expected, inverse)
        eps = torch.finfo(torch.float32).eps / 2
        gamma = len(inverse.terms) * eps / (1 - len(inverse.terms) * eps)
        assert ((actual.double() - exact).abs() <= gamma * magnitude + 1e-300).all()
    assert before["selected_row_n128_windows"] == after["selected_row_n128_windows"]
    assert all(torch.equal(value, current[key]) for key, value in trace.items())
    assert work["rhs_code_plane_gather_values"] == 0
    assert work["proposed_int8_argument_panel_bytes"] <= 2 * 1024**2
    assert work["proposed_int8_result_panel_bound_bytes"] <= 2 * 1024**2
    if len(mask) == 128:
        assert work["proposed_int8_result_panel_bound_bytes"] == 2 * 1024**2
