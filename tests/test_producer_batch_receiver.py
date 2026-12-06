"""Batching must preserve all old source/dot/retirement/output identities."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from producer_batch_receiver import prepare, replay
from producer_online_receiver import replay as scalar_replay
from producer_zero_headers import quantize, MetadataHeaders


@pytest.mark.parametrize("channels,outputs", ((1, 1), (32, 7), (257, 129)))
def test_all_partial_hashes_and_final_bits_match_scalar_receiver(channels, outputs):
    torch.set_num_threads(2)
    rng = np.random.default_rng(channels)
    source = rng.normal(size=(2, channels, 6, 6)).astype(np.float32)
    source[0, :, 1:3, 2:4] = 0
    weights = rng.normal(size=(outputs, channels, 3, 3)).astype(np.float32)
    bias = rng.normal(size=outputs).astype(np.float32)
    tagged = quantize(torch.from_numpy(source))
    expected = scalar_replay(
        tagged.grid,
        weights,
        bias,
        header_provider=MetadataHeaders(tagged.headers.numpy(), channels),
    )
    actual = replay(tagged.grid, prepare(weights, bias))
    assert actual.partials == expected.partials
    np.testing.assert_array_equal(
        actual.output.view(np.uint32), expected.output.view(np.uint32)
    )
    for key in (
        "low_vectors",
        "high_vectors",
        "issued_vectors",
        "zero_coordinate_rows",
        "zero_weight_coordinate_rows",
        "merged_coordinate_vectors",
        "paired_merge_scalar_additions",
    ):
        assert actual.work[key] == expected.work[key], key
    assert actual.work["scalar_inverse_additions"] == sum(
        p["scalar_inverse_additions"] for p in expected.panels
    )
    assert (
        actual.work["software_integer_matmul_calls"]
        <= expected.work["integer_product_calls"]
    )


def test_reused_preparation_and_disabled_fingerprints_preserve_results():
    rng = np.random.default_rng(411)
    source = torch.from_numpy(rng.normal(size=(1, 32, 6, 6)).astype(np.float32))
    tagged = quantize(source)
    prepared = prepare(rng.normal(size=(7, 32, 3, 3)).astype(np.float32))
    a = replay(tagged.grid, prepared)
    b = replay(tagged.grid, prepared, record_partials=False)
    assert not b.partials and a.work == b.work
    np.testing.assert_array_equal(a.output.view(np.uint32), b.output.view(np.uint32))
