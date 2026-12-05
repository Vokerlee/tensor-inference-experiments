"""Strong tap/channel packing and explicit scalar-correction accounting."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_spatial_affine_winograd import direct_vectors, quantize, screen_group


def test_direct_baseline_packs_live_channels_before_padding():
    source = np.ones((2, 128, 4, 4), np.int8)
    np.testing.assert_array_equal(direct_vectors(source), [20, 20])
    source[:] = 0
    np.testing.assert_array_equal(direct_vectors(source), [0, 0])


def test_dc_recentering_preserves_eligibility_and_counts_correction_work():
    source = np.full((2, 128, 6, 6), 100, np.int8)
    weight = np.ones((130, 128, 3, 3), np.int8)
    rows, arrays = screen_group(source, weight)
    plain = next(
        row
        for row in rows
        if row["source_mode"] == "none" and row["weight_mode"] == "none"
    )
    dc = next(
        row
        for row in rows
        if row["source_mode"] == "dc" and row["weight_mode"] == "none"
    )
    assert plain["saved_vectors"] == 0
    assert dc["selected_tile_panels"] == 16
    assert dc["source_offset_scalar_multiplications"] == 8 * 130
    assert dc["weight_offset_scalar_multiplications"] == 0
    assert dc["direct_zero_aware_packed_vectors"] == 8 * 20 * 2
    assert not arrays["none-none-selected"].any()


def test_containing_pot_and_zero_headers_not_linear_scale():
    codes, exponents = quantize(
        np.array([[0, 0], [127, -127], [128, 1]], np.float32), (1,), 8
    )
    np.testing.assert_array_equal(exponents, [0, 0, 1])
    np.testing.assert_array_equal(codes, [[0, 0], [127, -127], [64, 0]])
