"""Independent temporal convolution, exact fallback and future-frame invariance."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exact_temporal_winograd import evaluate, prepare


@pytest.mark.parametrize("block", [128, 256])
def test_exact_headroom_witness_matches_independent_fp64_convolution(block):
    generator = torch.Generator().manual_seed(359)
    source = torch.randint(-31, 32, (4, 7, block), generator=generator, dtype=torch.int8)
    exponents = torch.randint(0, 2, (4, 7, 1), generator=generator, dtype=torch.int32)
    weights = torch.randint(-31, 32, (3, block, 13), generator=generator, dtype=torch.int8)
    scales = torch.zeros(1, 13, dtype=torch.int32)
    prepared = prepare(weights, scales, block)
    actual, stats = evaluate(source, exponents, prepared)
    decoded = torch.ldexp(source.double(), exponents)
    expected = torch.stack([sum(decoded[t + k] @ weights[k].double() for k in range(3))
                            for t in range(2)], dim=1)
    torch.testing.assert_close(actual.double(), expected, rtol=0, atol=0)
    assert stats["fast_rows_per_group"] == [7]
    assert stats["issued_partial_vectors"] == 4 * 7


def test_mixed_guard_decisions_and_k_order_match_forced_direct_bit_for_bit():
    generator = torch.Generator().manual_seed(367)
    source = torch.randint(-31, 32, (4, 5, 512), generator=generator, dtype=torch.int8)
    exponents = torch.zeros(4, 5, 2, dtype=torch.int32)
    exponents[3, 0] = 10
    weights = torch.randint(-31, 32, (3, 512, 9), generator=generator, dtype=torch.int8)
    scales = torch.randint(-4, 5, (2, 9), generator=generator, dtype=torch.int32)
    prepared = prepare(weights, scales)
    actual, stats = evaluate(source, exponents, prepared)
    direct, direct_stats = evaluate(source, exponents, prepared, force_direct=True)
    torch.testing.assert_close(actual, direct, rtol=0, atol=0)
    assert stats["fast_rows_per_group"] == [4, 4]
    assert stats["direct_rows_per_group"] == [1, 1]
    assert stats["issued_partial_vectors"] < direct_stats["issued_partial_vectors"]


def test_future_frame_changes_guard_but_cannot_change_earlier_output():
    source = torch.ones(4, 1, 128, dtype=torch.int8)
    exponents = torch.zeros(4, 1, 1, dtype=torch.int32)
    weights = prepare(torch.ones(3, 128, 1, dtype=torch.int8),
                      torch.zeros(1, 1, dtype=torch.int32), 128)
    before, before_stats = evaluate(source, exponents, weights)
    exponents[3] = 10
    after, after_stats = evaluate(source, exponents, weights)
    assert before_stats["fast_rows_per_group"] == [1]
    assert after_stats["fast_rows_per_group"] == [0]
    torch.testing.assert_close(before[:, 0], after[:, 0], rtol=0, atol=0)
    assert not torch.equal(before[:, 1], after[:, 1])


def test_transformed_weight_overflow_uses_direct_path_without_clipping():
    weights = prepare(torch.full((3, 128, 1), 127, dtype=torch.int8),
                      torch.zeros(1, 1, dtype=torch.int32), 128)
    source = torch.ones(4, 1, 128, dtype=torch.int8)
    result, stats = evaluate(source, torch.zeros(4, 1, 1, dtype=torch.int32), weights)
    assert result[0, 0, 0] == 3 * 128 * 127
    assert stats["direct_rows_per_group"] == [1]
