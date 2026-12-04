"""Explicit candidate traversal and strongest accumulator-bound controls."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_partial_bank_layout import accumulation_bounds, ordered, restore


def test_candidate_orders_preserve_all_output_coordinates():
    cube = np.arange(2 * 3 * 4 * 128).reshape(2, 3, 4, 128)
    for order, first_axis in [("mgn", 0), ("gnm", 1), ("ngm", 2)]:
        result = ordered(cube, order)
        np.testing.assert_array_equal(restore(result, cube.shape, order), cube)
        np.testing.assert_array_equal(result[0], cube[0, 0, 0])
    np.testing.assert_array_equal(ordered(cube, "gnm")[1], cube[1, 0, 0])
    np.testing.assert_array_equal(ordered(cube, "ngm")[2], cube[0, 1, 0])
    metadata = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    np.testing.assert_array_equal(
        restore(ordered(metadata, "gnm"), metadata.shape, "gnm"), metadata
    )


def test_accumulator_bounds_do_not_assume_all_partials_must_spill():
    result = accumulation_bounds((4, 16, 32, 128))
    assert result["whole_sampled_output_state_bytes"] == 65536
    assert result["one_panel_all_sampled_rows_state_bytes"] == 2048
    assert result["near_core_retention_final_write_transactions"] == 128
    assert result["sram_accumulation_read_modify_write_transactions"] == 31 * 128
