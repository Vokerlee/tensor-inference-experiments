from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from raw_winograd_frontends import transform
from raw_winograd_receiver import evaluate
from winograd_precision_control import coefficients, evaluate as historical


@pytest.mark.parametrize("channels", [7, 257])
def test_historical_products_steps_and_outputs_match_with_channel_tail(channels):
    rng = np.random.default_rng(channels)
    patches = (
        torch.from_numpy(rng.normal(size=(2, channels, 6, 6)).astype(np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    weight = (
        torch.from_numpy(rng.normal(size=(3, channels, 3, 3)).astype(np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    source, kernel = coefficients(patches, weight)
    arrays, groups = historical(source, kernel, None, activation_bits=8, weight_bits=8)
    seen = []

    def retire(group, products):
        assert group == len(seen) and not products.flags.writeable
        with pytest.raises(ValueError):
            products[0, 0, 0] = 0
        seen.append(group)

    outputs, actual, work = evaluate(source, kernel, retire=retire)
    assert seen == list(range((channels + 255) // 256))
    np.testing.assert_array_equal(
        outputs["late"].view(np.uint32), arrays["output"].view(np.uint32)
    )
    for old, new in zip(groups, actual):
        assert all(old[k] == new[k] for k in old)
    assert work["early_inverse_vector_additions"] > 0


def test_reciprocal_code_changes_are_audited_against_exact_rational_ratio():
    witness = np.array([1065616038, 1059134832], np.uint32).view(np.float32)
    source = np.broadcast_to(witness, (16, 4, 2)).copy()
    weights = np.ones((16, 2, 1), np.float32)
    _, groups, _ = evaluate(source, weights, reciprocal=True)
    assert groups[0]["source_codes_different_from_division"] == 64
    assert groups[0]["changed_codes_reciprocal_matches_exact_ratio"] == 64
    assert groups[0]["changed_codes_division_matches_exact_ratio"] == 0
