"""A cache is history, not permission to assume a future native output."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from causal_video_samples import padded_source, temporal_pairs


def test_gathered_spatial_vectors_match_actual_convolution_with_cache():
    generator = torch.Generator().manual_seed(1523)
    source = torch.randn(2, 5, 4, 5, 7, generator=generator)
    cache = torch.randn(2, 5, 2, 5, 7, generator=generator)
    weight = torch.randn(3, 5, 3, 3, 3, generator=generator)
    combined = padded_source(source, cache, (1, 1, 1, 1, 2, 0))
    output = torch.nn.functional.conv3d(combined, weight)
    samples, positions = temporal_pairs(combined, output.shape, 7)
    coefficients = weight.permute(2, 1, 3, 4, 0).reshape(3, 45, 3)
    for pair in range(2):
        for frame in range(2):
            result = sum(samples[pair, frame + tap] @ coefficients[tap] for tap in range(3))
            flat = output[:, :, pair * 2 + frame].permute(0, 2, 3, 1).reshape(-1, 3)
            torch.testing.assert_close(result, flat[positions], rtol=2e-5, atol=2e-5)


def test_singleton_chunk_cannot_supply_a_two_output_tile():
    source = torch.ones(1, 2, 1, 3, 3)
    combined = padded_source(source, None, (1, 1, 1, 1, 2, 0))
    samples, _ = temporal_pairs(combined, (1, 7, 1, 3, 3), 4)
    assert samples.shape == (0, 4, 4, 18)
    assert not combined[:, :, :2].any()


def test_incompatible_source_geometry_is_rejected():
    with pytest.raises(ValueError):
        temporal_pairs(torch.ones(1, 2, 4, 3, 3), (1, 3, 2, 3, 3), 4)
