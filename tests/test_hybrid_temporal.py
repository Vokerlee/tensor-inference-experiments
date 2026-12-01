"""A hybrid must preserve the existing precision policy and complete arithmetic."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exact_temporal_winograd import prepare
from headroom_temporal import evaluate as old_evaluate
from hybrid_temporal import evaluate, prepare as hybrid_weights
from temporal_source_screen import encode_source


@pytest.mark.parametrize("minimum", [8, 7, 6])
@pytest.mark.parametrize("block", [128, 256])
def test_hybrid_preserves_old_selected_precision_outputs_and_counts(minimum, block):
    generator = torch.Generator().manual_seed(49723)
    source = torch.randn(4, 17, 2 * block, generator=generator)
    # Equal-scale positive sources enable the old lower-precision path;
    # opposite temporal signs keep A8 fallbacks available to the new path.
    source[:, :3] = 1
    source[1:3, 3:6] = -source[:1, 3:6]
    source[:, 6] = 0
    candidates = {bits: encode_source(source, bits, block=block) for bits in range(8, minimum - 1, -1)}
    weights = prepare(torch.randint(-31, 32, (3, 2 * block, 11), generator=generator, dtype=torch.int8),
                      torch.randint(-3, 4, (2, 11), generator=generator, dtype=torch.int32), block)
    expected, old = old_evaluate(candidates, weights)
    actual, stats = evaluate(candidates, hybrid_weights(weights))
    direct, control = evaluate(candidates, hybrid_weights(weights), force_direct=True)
    assert actual.numpy().tobytes() == expected.numpy().tobytes() == direct.numpy().tobytes()
    assert stats["selected_precision_row_k_groups"] == old["selected_precision_row_k_groups"]
    assert stats["issued_partial_vectors"] <= old["issued_partial_vectors"]
    assert sum(stats["algorithm_row_k_groups"].values()) == 34
    assert control["algorithm_row_k_groups"] == {"four": 0, "five": 0, "direct": 34}


def test_five_fallback_executes_only_its_five_products(monkeypatch):
    import two_tap_temporal
    import zero_aware_temporal
    from winograd_streaming import product

    # u+v+w overflows, while u+v fits; no four-product row is legal.
    weights = prepare(torch.full((3, 256, 3), 63, dtype=torch.int8), torch.zeros(1, 3, dtype=torch.int32))
    generator = torch.Generator().manual_seed(1276)
    base = torch.randint(-40, 41, (5, 256), generator=generator).float()
    source = torch.stack((base + 1, base, base - 1, base + 2))
    candidates = {8: encode_source(source, 8)}
    calls = []

    def counted(lhs, rhs):
        calls.append(lhs.shape[0] * lhs.shape[1])
        return product(lhs, rhs)

    monkeypatch.setattr(two_tap_temporal, "product", counted)
    monkeypatch.setattr(zero_aware_temporal, "product", counted)
    actual, stats = evaluate(candidates, hybrid_weights(weights))
    issued_rows = sum(calls)
    expected, _ = old_evaluate(candidates, weights, force_direct=True)
    assert torch.equal(actual, expected)
    assert stats["algorithm_row_k_groups"] == {"four": 0, "five": 5, "direct": 0}
    assert issued_rows == stats["issued_partial_vectors"] == 25
