"""Every active digit pair must be charged, including low/high zero patterns."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_spatial_winograd_digits import screen_group


def test_digit_products_are_not_counted_as_one_wide_product():
    source = np.full((1, 128, 6, 6), 100, np.int8)
    weight = np.full((130, 128, 3, 3), 70, np.int8)
    rows, saved = screen_group(source, weight)
    for row in rows:
        assert (
            sum(row["low_low_low_high_high_low_high_high_selected_vectors"])
            <= row["selected_core_and_fallback_vectors"]
        )
        key = f"{int(row['factored_endpoints'])}-{row['source_mode']}-{row['weight_mode']}-"
        a = saved[key + "source_digit_presence"].astype(np.int32).sum(-1)
        b = saved[key + "weight_digit_presence"].astype(np.int32).sum(-1)
        expected = (a[:, :, None] * b[:, None, :]).sum(0)
        np.testing.assert_array_equal(saved[key + "candidate_vectors"], expected)
    assert any(
        row["low_low_low_high_high_low_high_high_selected_vectors"][-1] > 0
        for row in rows
    )


def test_zero_sources_are_not_sold_as_a_fast_winograd_path():
    source = np.zeros((1, 128, 6, 6), np.int8)
    weight = np.ones((128, 128, 3, 3), np.int8)
    rows, _ = screen_group(source, weight)
    assert all(
        row["direct_vectors"]
        == row["saved_vectors"]
        == row["selected_tile_panels"]
        == 0
        for row in rows
    )
