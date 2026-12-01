"""Width and padding controls prevent artificial packing gains."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from causal_video_samples import temporal_pairs
from screen_producer_width import required_widths, sampled_pixels, storage_counts


def test_signed_width_boundaries_and_negative_asymmetry():
    numbers = torch.tensor([0, -1, 1, -2, 2, -64, 63, 64, -128, 127], dtype=torch.int8)
    actual = required_widths(numbers[:, None].expand(-1, 32))
    assert actual.tolist() == [0, 1, 2, 2, 3, 7, 7, 8, 8, 8]


def test_overlapping_windows_deduplicate_and_separate_known_padding():
    source = torch.zeros(1, 256, 6, 5, 6, dtype=torch.bfloat16)
    source[:, :, 2:, 1:-1, 1:-1] = torch.arange(256).bfloat16()[None, :, None, None, None]
    values, positions = temporal_pairs(source, (1, 128, 4, 3, 4), 12)
    row = {"padded_shape": list(source.shape), "cache_shape": None}
    data = {"source": values.float().numpy(), "positions": positions.numpy()}
    groups = sampled_pixels(row, data)
    assert len(groups["interior"]) == 4 * 3 * 4
    assert len(groups["temporal_padding"]) == 2 * 3 * 4
    assert len(groups["spatial_padding"]) == 6 * (5 * 6 - 3 * 4)
    assert not groups["temporal_padding"].count_nonzero()
    corrupted = data["source"].copy()
    corrupted[0, 2, 0, 4] += 1
    with pytest.raises(ValueError, match="overlapping"):
        sampled_pixels(row, {**data, "source": corrupted})


def test_global_header_pairing_and_explicit_descriptor_costs():
    counts = storage_counts(torch.zeros(3, 256, dtype=torch.bfloat16))
    assert counts["fixed_plain_bytes"] == 768 + 6
    assert counts["fixed_continuation_bytes"] == 768 + 96 + 6
    assert counts["variable_code_side_descriptor_offset_header_bytes"] == 24 + 6
    assert counts["variable_per_block_32B_aligned_plus_header_bytes"] == 96 + 6
    assert counts["all_zero_children"] == 24


def test_temporal_prefix_counts_only_real_past_pixels_not_current_chunk_values():
    source = torch.ones(1, 128, 6, 5, 6, dtype=torch.bfloat16)
    source[:, :, :, 0] = source[:, :, :, -1] = 0
    source[:, :, :, :, 0] = source[:, :, :, :, -1] = 0
    values, positions = temporal_pairs(source, (1, 128, 4, 3, 4), 12)
    row = {'padded_shape': list(source.shape), 'cache_shape': [1, 128, 2, 3, 4]}
    data = {'source': values.float().numpy(), 'positions': positions.numpy()}
    history = sampled_pixels(row, data, maximum_frame=2)
    assert len(history['interior']) == 2 * 3 * 4
    assert len(history['spatial_padding']) == 2 * (5 * 6 - 3 * 4)
    assert 'temporal_padding' not in history
    with pytest.raises(ValueError):
        sampled_pixels(row, data, maximum_frame=0)
