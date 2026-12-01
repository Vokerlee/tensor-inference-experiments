"""A low-precision candidate is useful only when the receiving path can use it."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exact_temporal_winograd import prepare
from headroom_temporal import evaluate, select
from temporal_source_screen import encode_source


def test_ineligible_weights_keep_original_int8_source_without_precision_loss():
    source = torch.linspace(-1, 1, 4 * 3 * 256).reshape(4, 3, 256)
    candidates = {bits: encode_source(source, bits) for bits in (8, 7, 6)}
    weights = prepare(torch.full((3, 256, 7), 127, dtype=torch.int8), torch.zeros(1, 7, dtype=torch.int32))
    codes, exponents, chosen = select(candidates, weights)
    assert not chosen.any()
    torch.testing.assert_close(codes, candidates[8][0], rtol=0, atol=0)
    torch.testing.assert_close(exponents, candidates[8][1], rtol=0, atol=0)


def test_higher_precision_is_preferred_and_lower_precision_only_enables_a_fast_path():
    # A common positive temporal value overflows the INT8 sum plane, while
    # the exact INT7 representation fits. No extra product decides this.
    source = torch.ones(4, 2, 256)
    candidates = {bits: encode_source(source, bits) for bits in (8, 7, 6)}
    weights = prepare(torch.ones(3, 256, 7, dtype=torch.int8), torch.zeros(1, 7, dtype=torch.int32))
    _, _, chosen = select(candidates, weights)
    assert torch.equal(chosen, torch.full_like(chosen, 7))
    actual, stats = evaluate(candidates, weights)
    direct, _ = evaluate(candidates, weights, force_direct=True)
    torch.testing.assert_close(actual, direct, rtol=0, atol=0)
    assert stats["selected_precision_row_k_groups"]["7-fast"] == 2
    assert stats["issued_partial_vectors"] == 2


def test_mixed_candidates_preserve_matched_selected_direct_output_across_k_groups():
    generator = torch.Generator().manual_seed(1549)
    source = torch.randn(4, 7, 512, generator=generator)
    candidates = {bits: encode_source(source, bits) for bits in (8, 7, 6)}
    weights = prepare(torch.randint(-31, 32, (3, 512, 7), generator=generator, dtype=torch.int8),
                      torch.zeros(2, 7, dtype=torch.int32))
    actual, _ = evaluate(candidates, weights)
    direct, _ = evaluate(candidates, weights, force_direct=True)
    torch.testing.assert_close(actual, direct, rtol=0, atol=0)


def test_prepared_weight_control_can_lower_precision_even_when_current_source_rejects_fast_path():
    source = torch.ones(4, 2, 256)
    source[3] = 1024
    candidates = {bits: encode_source(source, bits) for bits in (8, 7)}
    weights = prepare(torch.ones(3, 256, 7, dtype=torch.int8), torch.zeros(1, 7, dtype=torch.int32))
    _, _, dynamic = select(candidates, weights)
    _, _, prepared_only = select(candidates, weights, policy="weights-only")
    assert not dynamic.any()
    assert torch.equal(prepared_only, torch.full_like(prepared_only, 7))
    _, stats = evaluate(candidates, weights, policy="weights-only")
    assert stats["selected_precision_row_k_groups"]["7-static"] == 2
    assert stats["fast_rows_per_group"] == [0]


def test_precision_selection_can_add_a_dependency_within_the_supplied_tile():
    # First direct output uses a,b,c. The precision selector also reads d;
    # changing d can therefore change that first approximate output.
    source = torch.ones(4, 1, 256)
    source[:, :, 1] = 17 / 64
    modified = source.clone()
    modified[3] = 1024
    weights = prepare(torch.ones(3, 256, 1, dtype=torch.int8), torch.zeros(1, 1, dtype=torch.int32))
    a = {bits: encode_source(source, bits) for bits in (8, 7)}
    b = {bits: encode_source(modified, bits) for bits in (8, 7)}
    first, _ = evaluate(a, weights)
    second, _ = evaluate(b, weights)
    assert first[0, 0, 0] + 3 / 64 == second[0, 0, 0]
    # On a fixed INT8 grid, the original direct dependency is unchanged.
    fixed_a, _ = evaluate({8: a[8]}, weights, force_direct=True)
    fixed_b, _ = evaluate({8: b[8]}, weights, force_direct=True)
    assert fixed_a[0, 0, 0] == fixed_b[0, 0, 0]
