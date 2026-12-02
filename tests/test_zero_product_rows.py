"""Zero-row compaction is symmetric and cannot suppress nonfinite products."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from winograd_streaming import product
from zero_product_rows import elide_zero_rows


def operands():
    generator = torch.Generator().manual_seed(60720)
    lhs = torch.randint(-7, 8, (3, 5, 128), generator=generator).bfloat16()
    rhs = torch.randint(-7, 8, (3, 128, 129), generator=generator).bfloat16()
    lhs[0, 1::2] = 0
    lhs[1] = 0
    return lhs, rhs


def test_partial_rows_and_whole_planes_preserve_integer_output_bytes():
    lhs, rhs = operands()
    expected = product(lhs, rhs)
    with elide_zero_rows() as counts:
        actual = product(lhs, rhs)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert counts["dense_plane_rows"] == 15
    assert counts["selected_plane_rows"] == 8
    assert counts["selected_row_n128_windows"] == 16
    assert counts["selected_weight_planes"] == 2
    assert counts["lhs_scalar_values_inspected"] == lhs.numel()
    assert counts["lhs_scalar_values_gathered"] == 3 * 128


def test_nonfinite_rhs_keeps_zero_rows_to_preserve_nan_results():
    lhs = torch.zeros(1, 2, 128, dtype=torch.bfloat16)
    rhs = torch.ones(1, 128, 3, dtype=torch.bfloat16)
    rhs[0, 0, 1] = float("inf")
    expected = product(lhs, rhs)
    with elide_zero_rows() as counts:
        actual = product(lhs, rhs)
    torch.testing.assert_close(actual, expected, equal_nan=True)
    assert counts["selected_plane_rows"] == 2
    assert counts["nonfinite_rhs_planes"] == 1


def test_nested_scopes_restore_the_enclosing_counter():
    lhs, rhs = operands()
    with elide_zero_rows() as outer:
        product(lhs, rhs)
        with elide_zero_rows() as inner:
            product(lhs, rhs)
        product(lhs, rhs)
    assert outer["product_invocations"] == 2
    assert inner["product_invocations"] == 1


def test_elision_does_not_bypass_the_engine_operand_contract():
    import pytest
    from winograd_streaming import _PRODUCT_BACKEND

    token = _PRODUCT_BACKEND.set("engine")
    try:
        with elide_zero_rows(), pytest.raises(ValueError):
            product(torch.zeros(1, 2, 128), torch.zeros(1, 128, 3))
    finally:
        _PRODUCT_BACKEND.reset(token)
