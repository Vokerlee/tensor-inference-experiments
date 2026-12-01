"""Five-product algebra retains encoded inputs and the direct FP32 result."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exact_temporal_winograd import prepare as old_weights
from two_tap_temporal import evaluate, prepare
from zero_aware_temporal import evaluate as old_evaluate


@pytest.mark.parametrize("block", [128, 256])
def test_guarded_five_products_match_original_direct_with_scales_and_fallback(block):
    generator = torch.Generator().manual_seed(20261203)
    b = torch.randint(-60, 61, (23, 2 * block), generator=generator, dtype=torch.int8)
    a = (b.int() + torch.randint(-9, 10, b.shape, generator=generator)).to(torch.int8)
    c = (b.int() + torch.randint(-9, 10, b.shape, generator=generator)).to(torch.int8)
    d = torch.randint(-127, 128, b.shape, generator=generator, dtype=torch.int8)
    codes = torch.stack((a, b, c, d))
    codes[:, 0] = 0
    exponents = torch.zeros(4, 23, 2, dtype=torch.int32)
    exponents[0, ::3] = 1
    exponents[2, ::4] = -1
    exponents[0, 3] = 5
    weights = torch.randint(-63, 64, (3, 2 * block, 13), generator=generator, dtype=torch.int8)
    scale = torch.randint(-5, 6, (2, 13), generator=generator, dtype=torch.int32)
    expected, old_stats = old_evaluate(codes, exponents, old_weights(weights, scale, block), force_direct=True)
    actual, stats = evaluate(codes, exponents, prepare(weights, scale, block))
    direct, control = evaluate(codes, exponents, prepare(weights, scale, block), force_direct=True)
    assert actual.numpy().tobytes() == expected.numpy().tobytes() == direct.numpy().tobytes()
    assert 0 < sum(stats["fast_rows_per_group"]) < 46
    assert stats["issued_partial_vectors"] < control["issued_partial_vectors"] <= old_stats["issued_partial_vectors"]


def test_equal_code_reuse_is_valid_with_different_scales_and_beats_strong_baseline():
    codes = torch.full((4, 3, 256), 63, dtype=torch.int8)
    exponents = torch.zeros(4, 3, 1, dtype=torch.int32)
    exponents[0, 1] = 1
    weights = torch.ones(3, 256, 7, dtype=torch.int8)
    scales = torch.zeros(1, 7, dtype=torch.int32)
    actual, stats = evaluate(codes, exponents, prepare(weights, scales))
    direct, control = evaluate(codes, exponents, prepare(weights, scales), force_direct=True)
    expected, _ = old_evaluate(codes, exponents, old_weights(weights, scales), force_direct=True)
    assert actual.numpy().tobytes() == direct.numpy().tobytes() == expected.numpy().tobytes()
    assert control["issued_partial_vectors"] == 9  # Three weights, three unique rows each.
    assert stats["issued_partial_vectors"] == 7  # Two equal-scale rows use two products; other falls back.


def test_nonrepresentable_prepared_shared_weight_keeps_original_direct():
    codes = torch.ones(4, 5, 256, dtype=torch.int8)
    exponent = torch.zeros(4, 5, 1, dtype=torch.int32)
    weights = torch.full((3, 256, 3), 127, dtype=torch.int8)
    scale = torch.zeros(1, 3, dtype=torch.int32)
    prepared = prepare(weights, scale)
    assert not prepared.eligible.any()
    actual, stats = evaluate(codes, exponent, prepared)
    direct, _ = old_evaluate(codes, exponent, old_weights(weights, scale), force_direct=True)
    assert torch.equal(actual, direct)
    assert stats["fast_rows_per_group"] == [0]


def test_group_setup_budget_rejects_small_saving_before_any_fast_product():
    codes = torch.ones(4, 5, 256, dtype=torch.int8)
    exponents = torch.zeros(4, 5, 1, dtype=torch.int32)
    weights = prepare(torch.ones(3, 256, 7, dtype=torch.int8), torch.zeros(1, 7, dtype=torch.int32))
    accepted, cheap = evaluate(codes, exponents, weights, setup_budget_vectors=4)
    rejected, costly = evaluate(codes, exponents, weights, setup_budget_vectors=5)
    direct, baseline = evaluate(codes, exponents, weights, force_direct=True)
    assert torch.equal(accepted, rejected) and torch.equal(rejected, direct)
    assert cheap["issued_partial_vectors"] == 10
    assert costly["issued_partial_vectors"] == baseline["issued_partial_vectors"] == 15
    assert costly["setup_rejected_k_groups"] == 1
    assert costly["selected_shared_weight_planes"] == 0
    assert cheap["selected_shared_weight_planes"] == 1
    assert cheap["candidate_saved_vectors_before_setup"] == costly["candidate_saved_vectors_before_setup"] == 5
    with pytest.raises(ValueError, match="setup budget"):
        evaluate(codes, exponents, weights, setup_budget_vectors=-1)
