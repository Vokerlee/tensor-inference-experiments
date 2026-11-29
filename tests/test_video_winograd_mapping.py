"""Padding and causal call boundaries must not be erased by logical MAC ratios."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from video_winograd_mapping import mappings


def convolution(channels, frames):
    return {"dimensions": 3, "groups": 1, "kernel": [3, 3, 3], "stride": [1, 1, 1],
            "dilation": [1, 1, 1], "channels": channels,
            "output_shape": [1, 128, frames, 2, 2]}


def counts(channels, frames):
    return {row["mapping"]: row["issued_partial_vectors"]
            for row in mappings(convolution(channels, frames))}


def test_full_3d_can_lose_to_direct_for_short_channel_reduction():
    result = counts(16, 2)
    assert result["packed-implicit"] == 16
    assert result["spatial-f2"] == 32
    assert result["full-3d-f2"] == 64


def test_full_3d_reduces_issued_work_for_wide_channels():
    result = counts(512, 2)
    assert result["packed-implicit"] == 432
    assert result["spatial-f2"] == 192
    assert result["full-3d-f2"] == 128


def test_separate_single_frame_chunks_cannot_share_a_temporal_output_tile():
    assert 2 * counts(512, 1)["full-3d-f2"] == 2 * counts(512, 2)["full-3d-f2"]
    assert 2 * counts(512, 1)["spatial-f2"] == counts(512, 2)["spatial-f2"]


def test_dilated_convolution_is_not_silently_counted_as_standard_winograd():
    call = convolution(512, 2)
    call["dilation"] = [2, 1, 1]
    assert mappings(call) == []
