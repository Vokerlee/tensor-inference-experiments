"""Count products actually issued and compare the unchanged integer result."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exact_temporal_winograd import evaluate as original, prepare
from zero_aware_temporal import evaluate


def test_zero_aware_prefix_prefers_three_products_and_matches_dense_reference():
    source = torch.zeros(4, 1, 256, dtype=torch.int8)
    source[2] = 2
    source[3] = 3
    exponents = torch.zeros(4, 1, 1, dtype=torch.int32)
    weights = prepare(torch.ones(3, 256, 7, dtype=torch.int8), torch.zeros(1, 7, dtype=torch.int32))
    actual, stats = evaluate(source, exponents, weights)
    expected, _ = original(source, exponents, weights, force_direct=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert stats["issued_partial_vectors"] == 3
    assert stats["fast_rows_per_group"] == [0]


def test_constant_source_really_issues_only_one_transform_product():
    source = torch.full((4, 3, 256), 20, dtype=torch.int8)
    exponents = torch.zeros(4, 3, 1, dtype=torch.int32)
    weights = prepare(torch.ones(3, 256, 7, dtype=torch.int8), torch.zeros(1, 7, dtype=torch.int32))
    actual, stats = evaluate(source, exponents, weights)
    expected, _ = original(source, exponents, weights, force_direct=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert stats["issued_partial_vectors"] == 3


def test_mixed_source_and_weight_scales_match_existing_dense_direct_bit_for_bit():
    generator = torch.Generator().manual_seed(1543)
    source = torch.randint(-31, 32, (4, 9, 512), generator=generator, dtype=torch.int8)
    source[:2, :3] = 0
    exponent = torch.randint(-1, 2, (4, 9, 2), generator=generator, dtype=torch.int32)
    weight = torch.randint(-31, 32, (3, 512, 7), generator=generator, dtype=torch.int8)
    weights = prepare(weight, torch.randint(-4, 5, (2, 7), generator=generator, dtype=torch.int32))
    expected, _ = original(source, exponent, weights, force_direct=True)
    for force_direct in (False, True):
        actual, _ = evaluate(source, exponent, weights, force_direct=force_direct)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
