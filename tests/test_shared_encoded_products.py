"""Row fusion must preserve exact logical partials and strong panel baselines."""

from dataclasses import replace
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from encoded_block_products import multiply as independent
from encoded_weight_bank import share
from shared_encoded_products import multiply, prepare, requests
from test_encoded_weight_bank import operands
from zero_product_rows import elide_zero_rows


def sources(first, second, rows=(3, 2)):
    g = torch.Generator().manual_seed(7405)
    codes = []
    scales = []
    for w, count in zip((first, second), rows):
        value = torch.randint(
            -127, 128, (w.codes.shape[0], count, 2, 256), generator=g, dtype=torch.int8
        )
        value.flatten(-2)[..., w.channels :] = 0
        codes.append(value)
        scales.append(torch.rand(value.shape[:-1], generator=g) / 17 + 0.01)
    return codes, scales


@pytest.mark.parametrize("rows", [(3, 2), (0, 2), (3, 0), (0, 0)])
@pytest.mark.parametrize("fallback", [False, True])
def test_original_outputs_and_k_epilogues_match_byte_for_byte(rows, fallback):
    first, second = operands()
    if fallback:
        first.codes[0, 0, 0] += 1 if first.codes[0, 0, 0] < 127 else -1
    first.scales[0, 1, 7] = torch.nextafter(
        first.scales[0, 1, 7], torch.tensor(float("inf"))
    )
    codes, scales = sources(first, second, rows)
    result, work, _ = multiply(
        codes[0], scales[0], codes[1], scales[1], prepare(share(first, second, [3, 0]))
    )
    for side, w in enumerate((first, second)):
        expected = (
            independent(codes[side], scales[side], w)[0]
            if rows[side]
            else torch.empty(w.codes.shape[0], 0, 129)
        )
        assert torch.equal(result[side], expected)
    groups = 2 * rows[0] * 2 + 5 * rows[1] * 2
    assert work["activation_groups"] == groups
    assert work["integer_partial_vectors"] == groups * 2
    assert work["output_dequant_scalar_multiplications"] == groups * 129 * 2


def test_single_scale_exception_changes_output_and_is_not_silently_aliased():
    first, second = operands()
    first.codes[0, 256, 7] = second.codes[3, 256, 7] = 1
    first.scales[0, 1, 7] = torch.nextafter(
        first.scales[0, 1, 7], torch.tensor(float("inf"))
    )
    a = torch.zeros(2, 1, 2, 256, dtype=torch.int8)
    a[0, 0, 1, 0] = 127
    b = torch.zeros(5, 1, 2, 256, dtype=torch.int8)
    sa, sb = torch.ones(a.shape[:-1]), torch.ones(b.shape[:-1])
    actual, _, _ = multiply(a, sa, b, sb, prepare(share(first, second, [3, 0])))
    expected = independent(a, sa, first)[0]
    wrong = independent(
        a, sa, replace(first, scales=torch.full_like(first.scales, 0.25))
    )[0]
    assert torch.equal(actual[0], expected)
    assert not torch.equal(actual[0], wrong)


def test_zero_aware_cold_panel_union_and_output_tail_bytes():
    first, second = operands()
    plan = prepare(share(first, second, [3, 0]))
    a = torch.ones(2, 3, 2, 256, dtype=torch.int8)
    b = torch.ones(5, 2, 2, 256, dtype=torch.int8)
    trace, work = requests(a, b, plan)
    assert work["conditional_independent_panel_requests"] == 28
    assert work["conditional_fused_panel_requests"] == 20
    assert work["conditional_saved_panel_requests"] == 8
    assert work["conditional_independent_valid_code_bytes"] == 7 * 2 * 256 * 129
    assert work["conditional_fused_valid_code_bytes"] == 5 * 2 * 256 * 129
    assert work["conditional_fused_padded_code_bytes"] == 20 * 256 * 128
    assert trace["fused_physical_planes"].tolist() == [3, 0, 1, 2, 4]
    a.zero_()
    _, work = requests(a, b, plan)
    assert work["conditional_saved_panel_requests"] == 0
    assert work["conditional_independent_panel_requests"] == 20


def test_rhs_zero_panel_is_removed_from_both_strong_comparators():
    first, second = operands()
    second.codes[3, 256:, 128] = 0
    first.codes[0, 256:, 128] = 0
    a = torch.ones(2, 3, 2, 256, dtype=torch.int8)
    b = torch.ones(5, 2, 2, 256, dtype=torch.int8)
    _, work = requests(a, b, prepare(share(first, second, [3, 0])))
    assert work["conditional_independent_panel_requests"] == 26
    assert work["conditional_fused_panel_requests"] == 19
    assert work["conditional_saved_panel_requests"] == 7


def test_actual_zero_row_execution_keeps_issued_windows_unchanged():
    first, second = operands()
    codes, scales = sources(first, second)
    codes[0][:, 1] = 0
    codes[1][3] = 0
    with elide_zero_rows() as original:
        expected = [
            independent(q, s, w)[0] for q, s, w in zip(codes, scales, (first, second))
        ]
    with elide_zero_rows() as shared:
        result, work, _ = multiply(
            codes[0],
            scales[0],
            codes[1],
            scales[1],
            prepare(share(first, second, [3, 0])),
        )
    assert all(torch.equal(a, b) for a, b in zip(expected, result))
    assert shared["selected_row_n128_windows"] == original["selected_row_n128_windows"]
    assert (
        shared["rhs_scalar_values_inspected"] < original["rhs_scalar_values_inspected"]
    )
    assert work["rhs_code_plane_gather_values"] > 0
    assert work["source_code_concatenation_values"] > 0


def test_duplicate_aliases_do_not_repeat_the_second_logical_product():
    first, second = operands()
    first.codes[1] = first.codes[0]
    codes, scales = sources(first, second)
    plan = prepare(share(first, second, [3, 3]))
    result, _, _ = multiply(codes[0], scales[0], codes[1], scales[1], plan)
    assert torch.equal(result[0], independent(codes[0], scales[0], first)[0])
    assert torch.equal(result[1], independent(codes[1], scales[1], second)[0])
