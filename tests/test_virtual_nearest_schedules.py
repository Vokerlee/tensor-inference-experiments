"""Virtual address control must preserve source values and pay live buffers."""

from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from virtual_nearest_schedules import axis_inventory


def test_unique_addresses_match_materialized_replication():
    for pixels in range(2, 22, 2):
        expanded = np.repeat(np.arange(pixels // 2), 2)
        for tile, count, peak, total in axis_inventory(pixels):
            sets = []
            for start in range(0, pixels // 2, tile):
                # Slice the actual interpolated source, including clipped borders.
                lo, hi = max(0, start * 2 - 1), min(pixels, 2 * (start + tile) + 1)
                sets.append(set(expanded[lo:hi].tolist()))
            expected = (len(sets), max(map(len, sets)), sum(map(len, sets)))
            assert (count, peak, total) == expected


def test_virtual_window_preserves_transform_and_integer_metadata():
    rng = np.random.default_rng(20261206)
    source = rng.integers(-127, 128, size=(5, 7, 9), dtype=np.int16)
    exponent = rng.integers(-8, 8, size=(5, 7), dtype=np.int16)
    full = np.repeat(np.repeat(source, 2, axis=0), 2, axis=1)
    tags = np.repeat(np.repeat(exponent, 2, axis=0), 2, axis=1)
    padded = np.pad(full, ((1, 1), (1, 1), (0, 0)))
    b = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], np.int64)
    for y, x in product(range(5), range(7)):
        original = padded[2 * y : 2 * y + 4, 2 * x : 2 * x + 4]
        virtual = np.zeros_like(original)
        for i, j in product(range(4), repeat=2):
            ey, ex = 2 * y + i - 1, 2 * x + j - 1
            if 0 <= ey < 10 and 0 <= ex < 14:
                virtual[i, j] = source[ey // 2, ex // 2]
                assert exponent[ey // 2, ex // 2] == tags[ey, ex]
        assert np.array_equal(virtual, original)
        a = np.einsum("ij,jkc,lk->ilc", b, virtual.astype(np.int64), b)
        expected = np.einsum("ij,jkc,lk->ilc", b, original.astype(np.int64), b)
        assert np.array_equal(a, expected)
        assert not a[2].any() and not a[:, 2].any()


@pytest.mark.parametrize("pixels", (0, 1, 3, 5))
def test_unaligned_destination_rejected(pixels):
    with pytest.raises(ValueError):
        axis_inventory(pixels)
