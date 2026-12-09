"""Coordinate-level layout tests, including the native no-pair boundary."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_single_mix_filter import source_rows


def test_spatial_rows_follow_vertical_pairs_and_horizontal_taps():
    values = np.arange(2 * 3 * 6 * 6).reshape(2, 3, 6, 6)
    actual = source_rows(values, "spatial6")
    row = 0
    for top in (0, 2):
        for left in range(4):
            for region in range(2):
                for plane in range(4):
                    expected = [
                        values[region, channel, top + plane, left + dx]
                        for dx in range(3) for channel in range(3)
                    ]
                    assert actual[plane, row].tolist() == expected
                row += 1


def test_temporal_pairs_remain_separate_and_taps_precede_channels():
    source = np.arange(2 * 4 * 3 * 5 * 9).reshape(2, 4, 3, 5, 9)
    actual = source_rows(source.reshape(2, 4, 3, 45), "temporal-channel-major")
    for pair in range(2):
        for row in range(3):
            for plane in range(4):
                expected = [
                    source[pair, plane, row, channel, tap]
                    for tap in range(9) for channel in range(5)
                ]
                assert actual[plane, pair * 3 + row].tolist() == expected
    assert source_rows(np.empty((0, 4, 3, 45)), "temporal-channel-major") is None
