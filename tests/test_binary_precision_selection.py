from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from binary_precision_selection import select
from nested_binary_precision import prepare
from opportunistic_precision import select_refinement


def test_zero_high_fine_values_fit_one_byte_without_sparse_repairs():
    source = np.zeros((1, 2, 256), np.float32)
    source[0, 0, :3] = [127.25, 1.1, -3.1]
    source[0, 1, :3] = [-127.75, 1.1, -3.1]
    prepared = prepare(source)
    legacy = select(prepared, mode="binary9-s4")
    improved = select(prepared, mode="binary9-s4-z0")
    assert not legacy.rows["fine"].any()
    assert improved.rows["fine"].all() and not improved.rows["selected_degree"].any()
    assert improved.codes.min() >= -128 and improved.codes.max() <= 127
    assert improved.statistics["zero_high_fine_rows"] == 2
    assert improved.statistics["source_sparse_count_and_entry_bytes"] == 0
    for selected in (legacy, improved):
        np.testing.assert_array_equal(
            np.ldexp(np.ones((1, 2), np.float32), selected.exponents), selected.steps
        )
    error = lambda result: (
        (result.codes * result.steps[..., None] - source) ** 2
    ).sum()
    assert error(improved) < error(legacy)


def test_admitting_zero_high_handles_minimum_grid_occupancy_change_explicitly():
    source = np.zeros((1, 1, 256), np.float32)
    source[0, 0, 0] = np.float32(0.75 * 2.0**-125)
    prepared = prepare(source)
    assert not prepared.coarse.codes.any() and prepared.fine.codes[0, 0, 0] == 1
    with pytest.raises(ValueError, match="occupancy"):
        select(prepared, mode="binary9-s4")
    result = select(prepared, mode="binary9-s4-z0")
    assert result.rows["fine"].item() == result.rows["live"].item() == 1
    assert result.rows["coarse_live"].item() == 0
    assert result.exponents.item() == -125


def test_legacy_and_fixed_modes_preserve_their_actual_source_queries():
    source = np.random.default_rng(42).normal(size=(2, 9, 256)).astype(np.float32)
    source[:, :, 0] = 50
    prepared = prepare(source)
    fixed = select(prepared, mode="binary8")
    np.testing.assert_array_equal(fixed.codes, prepared.coarse.codes)
    old = select_refinement(prepared.coarse, prepared.fine, threshold=4)
    legacy = select(prepared, mode="binary9-s4")
    np.testing.assert_array_equal(legacy.codes, old.codes)
    np.testing.assert_array_equal(legacy.steps, old.steps)
    zero = select(prepare(np.zeros((1, 1, 256), np.float32)), mode="binary9-s4-z0")
    assert not zero.rows["fine"].any() and not zero.codes.any()
