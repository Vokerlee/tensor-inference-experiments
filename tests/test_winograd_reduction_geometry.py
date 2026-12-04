"""Explicit tile enumeration checks partial boundaries and nominal ranks."""

import itertools
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_winograd_reduction_geometry import count_tiles


def test_boundary_counts_match_explicit_origins_in_two_and_three_dimensions():
    for dimensions in (2, 3):
        for extents in itertools.product(range(1, 9), repeat=dimensions):
            for tile in (2, 4):
                nominal = selected = points = 0
                for start in itertools.product(
                    *(range(0, size, tile) for size in extents)
                ):
                    valid = math.prod(
                        min(tile, size - pos)
                        for size, pos in zip(extents, start, strict=True)
                    )
                    nominal += 17
                    selected += min(17, 3 * valid)
                    points += valid
                assert count_tiles(extents, tile, 17, 3) == (nominal, selected, points)
                assert points == math.prod(extents)


def test_wider_reduction_reverses_the_c64_plane_wise_nominal_ranking():
    expected = {128: (20, 16), 256: (12, 16)}
    for reduction, (direct, transformed) in expected.items():
        per_point = (9 * 64 + reduction - 1) // reduction
        vectors = 16 * ((64 + reduction - 1) // reduction)
        assert count_tiles((2, 2), 2, vectors, per_point)[0] == transformed
        assert 4 * per_point == direct
