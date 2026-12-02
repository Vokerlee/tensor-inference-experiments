"""Strict receiving-kernel controls for actual shared-bank row fusion."""

from dataclasses import replace
import os
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paired_bilinear_runtime as runtime
from encoded_block_products import multiply as independent
from encoded_weight_bank import share
from paired_shared_weights import prepare as prepare_pair
from shared_encoded_products import multiply, prepare
from test_encoded_weight_bank import operands
from test_shared_encoded_products import sources
from winograd_streaming import use_product_backend
from zero_product_rows import elide_zero_rows

LIBRARY = os.environ.get("TIE_GATHER_LIBRARY")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not LIBRARY,
    reason="CUDA and explicit strict TIE_GATHER_LIBRARY required",
)


def strict():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


@pytest.mark.parametrize("rows", [(3, 2), (0, 2), (3, 0), (0, 0)])
@pytest.mark.parametrize("fallback", [False, True])
@torch.inference_mode()
def test_native_mixed_zero_masks_tails_and_scale_exceptions(rows, fallback):
    strict()
    a, b = operands()
    a.scales[0, 1, 7] = torch.nextafter(a.scales[0, 1, 7], torch.tensor(float("inf")))
    if fallback:
        a.codes[0, 0, 0] += 1 if a.codes[0, 0, 0] < 127 else -1
    codes, scales = sources(a, b, rows)
    if rows[0] > 1:
        codes[0][:, 1] = 0
    codes[1][3] = 0
    a, b = [replace(w, codes=w.codes.cuda(), scales=w.scales.cuda()) for w in (a, b)]
    codes, scales = [[x.cuda() for x in group] for group in (codes, scales)]
    with use_product_backend("engine", LIBRARY):
        with elide_zero_rows() as old:
            expected = [
                (
                    independent(q, s, w)[0]
                    if count
                    else torch.empty(w.codes.shape[0], 0, 129, device="cuda")
                )
                for q, s, w, count in zip(codes, scales, (a, b), rows)
            ]
        with elide_zero_rows() as new:
            actual, _, _ = multiply(
                *[x for pair in zip(codes, scales) for x in pair],
                prepare(share(a, b, [3, 0]))
            )
    assert all(
        torch.equal(x.view(torch.int32), y.view(torch.int32))
        for x, y in zip(actual, expected)
    )
    assert old["selected_row_n128_windows"] == new["selected_row_n128_windows"]


@pytest.mark.parametrize(
    "mask", [[False, False, False], [True, True, True], [True, False, True]]
)
@torch.inference_mode()
def test_native_policy_and_original_inverse_shapes_remain_identical(mask, monkeypatch):
    strict()
    g = torch.Generator().manual_seed(7410)
    weight = torch.randn(129, 257, 3, 3, generator=g).cuda()
    patches = torch.randn(3, 257, 6, 6, generator=g).cuda()
    families = {
        name: runtime.prepare(weight, family=name, observer_format="ipot8-r12")
        for name in ("f2", "sfc46")
    }
    monkeypatch.setattr(
        runtime, "choose", lambda a, b, margin: torch.tensor(mask, device=a.device)
    )
    shared, plan = prepare_pair(families)
    with use_product_backend("engine", LIBRARY), elide_zero_rows():
        expected, before, labels = runtime.evaluate(patches, families)
        actual, after, trace = runtime.evaluate(patches, shared, shared_plan=plan)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert all(torch.equal(value, trace[key]) for key, value in labels.items())
    assert before["observer"] == after["observer"]
