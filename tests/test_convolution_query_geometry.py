from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from convolution_query_geometry import (
    has_spatial_context, padded_layer_scope, query_groups, source_atoms,
)


@pytest.mark.parametrize("channels,expected", [(32, 1), (128, 4), (256, 0), (384, 4)])
def test_native_groups_match_independent_scalar_convolution(channels, expected):
    source = np.arange(6 * 6 * channels).reshape(1, channels, 6, 6)
    atom_size, groups = query_groups(channels)
    atoms = source_atoms(source, atom_size)
    for output, (y, x) in enumerate((y, x) for y in range(4) for x in range(4)):
        scalar = [source[0, c, y + ky, x + kx]
                  for ky in range(3) for kx in range(3) for c in range(channels)]
        actual = np.concatenate([atoms[0, ids[output]].ravel() for ids in groups])
        np.testing.assert_array_equal(actual, scalar)
    assert sum(bool(has_spatial_context(ids, channels, atom_size)[0])
               for ids in groups) == expected
    assert sum(ids.shape[1] * atom_size for ids in groups) == 9 * channels
    assert all(ids.shape[1] * atom_size <= 256 for ids in groups)


def test_window_identity_reuses_shared_source_positions():
    size, groups = query_groups(128)
    # Pixel (1,1) occurs at tap (1,1) of the first window and tap (1,0)
    # of the next. It is the same stored atom, despite different K grouping.
    first = np.concatenate([ids[0] for ids in groups])
    second = np.concatenate([ids[1] for ids in groups])
    assert first[4] == second[3] == 7
    assert size == 128


@pytest.mark.parametrize("height,width,channels", [(1, 1, 32), (2, 3, 128), (3, 4, 384)])
def test_border_scope_matches_explicit_padding(height, width, channels):
    size, groups = query_groups(channels, height=3, width=3)
    counts = dict(mixed=0, live=0, mixed_live=0)
    for y in range(height):
        for x in range(width):
            for ids in groups:
                pixels = ids[0] // (channels // size)
                valid = ((pixels // 3 + y - 1 >= 0) & (pixels // 3 + y - 1 < height)
                         & (pixels % 3 + x - 1 >= 0) & (pixels % 3 + x - 1 < width))
                live = int(valid.sum()) * size
                counts["live"] += live
                if len(np.unique(pixels[valid])) >= 2:
                    counts["mixed"] += 1
                    counts["mixed_live"] += live
    actual = padded_layer_scope([1, channels, height, width], [1, 129, height, width])
    assert actual["mixed_spatial_k256_vectors"] == counts["mixed"] * 2
    assert actual["nonpadding_scalar_products"] == counts["live"] * 129
    assert actual["mixed_spatial_nonpadding_scalar_products"] == counts["mixed_live"] * 129


def test_real_window_query_can_differ_after_early_rounding():
    from probe_late_convolution_queries import analyze

    source = np.zeros((1, 32, 6, 6), dtype=np.float32)
    source[0, 0, 0, 0] = 0.75
    source[0, 31, 0, 0] = 127
    source[0, 31, 0, 1] = 222
    arrays, summary = analyze(source)
    assert arrays["g0_requantized_code_changes"][0, 0] > 0
    assert sum(row["carrier_code_changes"] for row in summary["groups"]) == 0
    assert summary["groups"][0]["mixed_spatial"]
