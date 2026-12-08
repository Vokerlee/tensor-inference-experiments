"""Packing bytes cannot erase fixed returns or a misplaced extra FP32 pass."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from profile_coordinate_state_cost import placement_bytes


def test_interface_specific_traffic_can_improve_or_worsen_for_the_same_format():
    # 128 values, one update plus a final inverse read; fixed raw return512B.
    full = placement_bytes(1024, 512, 128, 512, narrow=False)
    half = placement_bytes(512, 256, 128, 512, narrow=True)
    assert half["inline_state_codec_bytes"] == full["inline_state_codec_bytes"] // 2
    assert full["raw_sram_staged_bytes"] == 2560
    assert half["raw_sram_staged_bytes"] == 1792
    assert half["post_fp32_store_codec_bytes"] == 2816
    assert half["post_fp32_store_codec_bytes"] > full["post_fp32_store_codec_bytes"]


def test_zero_work_and_invalid_counts():
    assert not any(placement_bytes(0, 0, 0, 0, narrow=True).values())
    with pytest.raises(ValueError):
        placement_bytes(-1, 0, 0, 0, narrow=True)


def test_initial_zero_state_is_a_separate_charged_write():
    empty = placement_bytes(10, 20, 2, 100, narrow=True)
    initialized = placement_bytes(10, 20, 2, 100, narrow=True, initialization=40)
    for key in (
        "retained_coordinate_logical_bytes",
        "inline_state_codec_bytes",
        "raw_sram_staged_bytes",
        "post_fp32_store_codec_bytes",
    ):
        assert initialized[key] == empty[key] + 40
