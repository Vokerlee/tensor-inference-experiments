"""Independent position enumeration for origins, boundaries and tails."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from producer_grid_geometry import axis, geometry


@pytest.mark.parametrize("length,tile,grid,origin", [
    (32, 2, 2, 0), (32, 2, 2, -1), (31, 4, 2, -1), (5, 4, 4, 0), (1, 2, 8, -1)])
def test_counts_match_per_position_cell_sets(length, tile, grid, origin):
    expected_requests = expected_complete = 0
    all_cells = {((position - origin) // grid) for position in range(length)}
    for start in range(-1, length - 1, tile):
        positions = {position for position in range(start, start + tile + 2) if 0 <= position < length}
        cells = {(position - origin) // grid for position in positions}
        expected_requests += len(cells)
        expected_complete += sum(
            all(position in positions for position in range(length)
                if (position - origin) // grid == cell) for cell in cells)
    actual = axis(length, tile, grid, 1, origin)
    assert actual["source_cells"] == len(all_cells)
    assert actual["cell_requests"] == expected_requests
    assert actual["complete_cell_requests"] == expected_complete


def test_alignment_reduces_uncached_requests_but_increases_boundary_metadata():
    regular = geometry(32, 32, 32)
    aligned = geometry(32, 32, 32, origin=-1)
    assert regular["uncached_scale_record_requests"] == 46**2
    assert aligned["uncached_scale_record_requests"] == 32**2
    assert regular["stored_scale_records"] == 16**2
    assert aligned["stored_scale_records"] == 17**2
    assert aligned["requests_covering_partial_cell"] == 0
    assert aligned["source_values"] == regular["source_values"]
