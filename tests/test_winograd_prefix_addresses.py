"""Independent checks of actual source coordinates, layout and implicit padding."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_winograd_prefix_refinement import addresses, observer_view


def test_address_maps_match_scalar_native_tensor_coordinates_in_both_layouts():
    op = dict(input_shape=[2, 32, 8, 12], output_shape=[2, 128, 8, 12])
    selected = np.array([0, 5, 6, 11], np.int64)
    for layout in ("nhwc", "nchw"):
        actual, cells = addresses(op, selected, layout)
        for r, index in enumerate(selected):
            batch, tile = divmod(int(index), 6)
            row, column = divmod(tile, 3)
            for y in range(6):
                for x in range(6):
                    yy, xx = 4 * row - 1 + y, 4 * column - 1 + x
                    for c in range(32):
                        if 0 <= yy < 8 and 0 <= xx < 12:
                            expected = (
                                ((batch * 8 + yy) * 12 + xx) * 32 + c
                                if layout == "nhwc"
                                else ((batch * 32 + c) * 8 + yy) * 12 + xx
                            )
                        else:
                            expected = -1
                        assert actual[r, y, x, c] == expected
                    assert (cells[r, y, x, 0] >= 0) == (expected >= 0)


def test_frozen_observer_uses_tile_major_rows_within_each_coordinate():
    value = np.arange(3 * 4 * 16 * 2).reshape(3, 4, 16, 2)
    actual = observer_view(value)
    for region in range(3):
        for tile in range(4):
            for coordinate in range(16):
                np.testing.assert_array_equal(
                    actual[coordinate, tile * 3 + region],
                    value[region, tile, coordinate],
                )
