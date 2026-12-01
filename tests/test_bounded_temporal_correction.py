"""Overflow corrections preserve exact encoded outputs without extra dense products."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from bounded_temporal_correction import evaluate, prepare_weights
from exact_temporal_winograd import prepare as prepare_full
from factored_temporal import evaluate as baseline
from two_tap_temporal import prepare as prepare_five


def prepared(kernel, exponent, block=256):
    return prepare_weights(prepare_full(kernel, exponent, block), prepare_five(kernel, exponent, block))


def witness(rows=3, groups=1):
    source = torch.tensor([20, 30, 41, 50], dtype=torch.int8)[:, None, None].expand(4, rows, groups * 256).clone()
    source[1:3, :, ::256] = 100
    exponents = torch.zeros(4, rows, groups, dtype=torch.int32)
    kernel = torch.ones(3, groups * 256, 7, dtype=torch.int8)
    weights = prepared(kernel, torch.zeros(groups, 7, dtype=torch.int32))
    return source, exponents, weights


def test_one_odd_plane_overflow_beats_factor_five_direct_and_matches_integer_convolution():
    source, exponent, weights = witness()
    actual, stats = evaluate(source, exponent, weights, cap=1)
    control, previous = baseline(source, exponent, weights)
    expected = torch.stack([sum(source[o + tap].long() @ weights.codes[tap].long() for tap in range(3))
                            for o in range(2)], dim=1).float()
    assert actual.numpy().tobytes() == expected.numpy().tobytes() == control.numpy().tobytes()
    assert stats['issued_partial_vectors'] == 12 < previous['issued_partial_vectors'] == 15
    assert stats['corrected_coordinates'] == stats['selected_corrected_row_k_groups'] == 3
    assert stats['sparse_weight_row_capacity_bytes'] + stats['exception_payload_bytes'] == 3 * 132


def test_zero_cap_and_source_span_outside_contract_keep_the_existing_baseline():
    source, exponent, weights = witness(groups=2)
    control, previous = baseline(source, exponent, weights)
    actual, stats = evaluate(source, exponent, weights, cap=0)
    assert actual.numpy().tobytes() == control.numpy().tobytes()
    assert stats['issued_partial_vectors'] == previous['issued_partial_vectors']
    exponent[0] = 2
    actual, stats = evaluate(source, exponent, weights)
    control, _ = baseline(source, exponent, weights)
    assert actual.numpy().tobytes() == control.numpy().tobytes()
    assert stats['selected_corrected_row_k_groups'] == 0


@pytest.mark.parametrize('cap', [1, 2, 4, 8])
def test_mixed_signs_scales_and_multi_k_match_direct_encoded_bytes(cap):
    generator = torch.Generator().manual_seed(49941)
    source, exponent, _ = witness(rows=13, groups=2)
    source[:, 3:] = torch.randint(-30, 31, source[:, 3:].shape, generator=generator, dtype=torch.int8)
    source[1:3, 3:, ::256] = 100
    exponent[:, 3:] = torch.randint(-1, 1, exponent[:, 3:].shape, generator=generator, dtype=torch.int32)
    kernel = torch.randint(-31, 32, (3, 512, 11), generator=generator, dtype=torch.int8)
    scale = torch.randint(-5, 1, (2, 11), generator=generator, dtype=torch.int32)
    weights = prepared(kernel, scale)
    actual, stats = evaluate(source, exponent, weights, cap=cap)
    direct, _ = baseline(source, exponent, weights, force_direct=True)
    assert actual.numpy().tobytes() == direct.numpy().tobytes()
    assert stats['selected_corrected_row_k_groups'] > 0
    assert stats['issued_partial_vectors'] <= stats['baseline_selected_partial_vectors']
    assert sum(stats['algorithm_row_k_groups'].values()) == 26


def test_capacity_guard_can_reject_two_corrections_for_one_saved_lhs_vector():
    source, exponent, weights = witness()
    source[1:3, :, 1] = 100
    accepted, optimistic = evaluate(source, exponent, weights, cap=2, capacity_guard=False)
    rejected, guarded = evaluate(source, exponent, weights, cap=2)
    assert accepted.numpy().tobytes() == rejected.numpy().tobytes()
    assert optimistic['selected_corrected_row_k_groups'] == 3
    assert guarded['selected_corrected_row_k_groups'] == 0
    assert guarded['capacity_rejected_row_k_groups'] == 3


def test_cap_above_eight_is_not_covered_by_this_fp32_proof():
    source, exponent, weights = witness()
    with pytest.raises(ValueError, match='cap0..8'):
        evaluate(source, exponent, weights, cap=9)


def test_maximum_residual381_and_mixed_binary_scales_match_independent_integer_outputs():
    source = torch.ones(4, 1, 256, dtype=torch.int8)
    source[0, 0, 0], source[2, 0, 0] = 127, -127
    exponent = torch.tensor([1, 0, 1, 0], dtype=torch.int32)[:, None, None]
    kernel = torch.tensor([63, 1, 63], dtype=torch.int8)[:, None, None].expand(3, 256, 3).clone()
    weights = prepared(kernel, torch.zeros(1, 3, dtype=torch.int32))
    actual, stats = evaluate(source, exponent, weights, cap=8)
    original = torch.ldexp(source.float(), exponent).long()
    expected = torch.stack([sum(original[o + tap] @ kernel[tap].long() for tap in range(3))
                            for o in range(2)], dim=1).float()
    assert actual.numpy().tobytes() == expected.numpy().tobytes()
    assert stats['corrected_coordinates'] == 3
    assert stats['selected_corrected_row_k_groups'] == 1
    assert stats['issued_partial_vectors'] == 3


def test_eight_overflow_coordinates_keep_exact_bytes_when_capacity_guard_is_disabled():
    source, exponent, weights = witness()
    source[1:3, :, :8] = 100
    actual, stats = evaluate(source, exponent, weights, cap=8, capacity_guard=False)
    expected = torch.stack([sum(source[o + tap].long() @ weights.codes[tap].long() for tap in range(3))
                            for o in range(2)], dim=1).float()
    assert actual.numpy().tobytes() == expected.numpy().tobytes()
    assert stats['corrected_coordinates'] == 24
    assert stats['selected_corrected_row_k_groups'] == 3
