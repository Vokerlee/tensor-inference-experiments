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
    assert len(actual.source_statistics) == (channels + 255) // 256
    for row in actual.source_statistics:
        norm = row["statistics"]["normalization"]
        assert sum(norm["common_shift_histogram"].values()) == 16 * 8
        assert (
            sum(row["statistics"]["reconciliation"]["scale_spread_histogram"].values())
            == 8
        )


def test_reused_preparation_and_disabled_fingerprints_preserve_results():
    rng = np.random.default_rng(411)
    source = torch.from_numpy(rng.normal(size=(1, 32, 6, 6)).astype(np.float32))
    tagged = quantize(source)
    prepared = prepare(rng.normal(size=(7, 32, 3, 3)).astype(np.float32))
    a = replay(tagged.grid, prepared)
    b = replay(tagged.grid, prepared, record_partials=False)
    assert not b.partials and a.work == b.work
    assert a.source_statistics == b.source_statistics
    np.testing.assert_array_equal(a.output.view(np.uint32), b.output.view(np.uint32))


def test_source_provider_records_once_per_group_without_changing_results():
    from producer_grid_stripes import prepare_stripe

    rng = np.random.default_rng(413)
    grid = quantize(
        torch.from_numpy(rng.normal(size=(1, 257, 6, 6)).astype(np.float32))
    ).grid
    prepared = prepare(rng.normal(size=(129, 257, 3, 3)).astype(np.float32))
    calls = []

    def provider(grid, first):
        calls.append(first)
        return prepare_stripe(grid, first)

    a = replay(grid, prepared)
    b = replay(grid, prepared, source_prepare=provider)
    assert calls == [0, 256, 0, 256]
    assert len(b.source_statistics) == 2 and a.source_statistics == b.source_statistics
    assert a.partials == b.partials and a.work == b.work
    np.testing.assert_array_equal(a.output.view(np.uint32), b.output.view(np.uint32))
