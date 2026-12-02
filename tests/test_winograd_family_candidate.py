"""Standard-family controls retain old arithmetic and physical counts."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rational_winograd import construct, F4_FAMILIES
from winograd_family_candidate import evaluate
from winograd_error_observer import evaluate_bf16, evaluate as old_evaluate, prepare


@pytest.mark.parametrize("format", ["linear", "pot", "bf16"])
def test_standard_family_preserves_existing_candidate_outputs_and_counts(format):
    generator = torch.Generator().manual_seed(60712)
    patches = torch.randn(2, 129, 6, 6, generator=generator).bfloat16().float()
    weights = torch.randn(7, 129, 3, 3, generator=generator).bfloat16().float()
    scheme = construct(4, F4_FAMILIES["standard"]).torch(dtype=torch.float32)
    actual, stats = evaluate(patches, weights, scheme, format=format)
    if format == "bf16":
        expected, previous = evaluate_bf16(patches, weights)
        count = previous["bf16_partial_vectors"]
    else:
        receiver = prepare(weights, torch.ones(7, 4, 4, 1), format=format)
        expected, _, previous = old_evaluate(patches, receiver)
        count = previous["integer_partial_vectors"]
    assert torch.equal(actual, expected)
    assert stats["input_vectors"] == count


def test_partial_k_and_n_windows_are_counted_physically():
    patches = torch.ones(2, 257, 6, 6)
    weights = torch.ones(129, 257, 3, 3)
    scheme = construct(4, F4_FAMILIES["nova-dyadic"]).torch(dtype=torch.float32)
    output, stats = evaluate(patches, weights, scheme)
    assert output.shape == (2, 129, 4, 4)
    assert stats["input_vectors"] == 36 * 2 * 2 * 2
    assert stats["weight_payload_bytes"] == 36 * 512 * 129
