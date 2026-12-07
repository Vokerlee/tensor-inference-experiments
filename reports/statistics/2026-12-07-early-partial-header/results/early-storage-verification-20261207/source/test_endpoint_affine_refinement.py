from pathlib import Path
from dataclasses import replace
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from affine_shared_refinement import prepare as shared_prepare
from endpoint_affine_refinement import prepare
from probe_endpoint_affine_refinement import verify_direct


def test_positive_and_negative_tails_admit_without_changing_fine_values():
    values = np.full((1, 3, 256), 200, np.float32)
    values[0, 0, :2] = 510
    values[0, 1] = -values[0, 0]
    values[0, 2] = 0
    old = shared_prepare(values)
    new = prepare(values)
    assert not old.selection.refined.any()
    np.testing.assert_array_equal(new.formats, [[2, 3, 0]])
    np.testing.assert_array_equal(new.refined, [[True, True, False]])
    np.testing.assert_array_equal(
        new.full_codes()[new.refined], old.fine.codes[new.refined]
    )
    assert new.statistics["coexisting_offset_high_rows"] == 2
    assert new.statistics["maximum_center_magnitude"] <= 383
    np.testing.assert_array_equal(new.full_codes()[0, 2], np.zeros(256))


def test_all_formats_preserve_selected_integer_product_before_fp32_scale():
    rng = np.random.default_rng(42)
    values = rng.normal(size=(1, 8, 256)).astype(np.float32)
    values[0, 0] = 200
    values[0, 0, :2] = 510
    values[0, 1] = -values[0, 0]
    new = prepare(values)
    old = shared_prepare(values)
    np.testing.assert_array_equal(new.refined | old.selection.refined, new.refined)
    np.testing.assert_array_equal(
        new.full_codes()[old.selection.refined], old.fine.codes[old.selection.refined]
    )
    w = rng.integers(-128, 128, size=(256, 128), dtype=np.int16).astype(np.int8)
    direct = new.full_codes().astype(np.int64) @ w.astype(np.int64)
    rebuilt = (
        new.low.astype(np.int64) @ w.astype(np.int64)
        + 256 * (new.high.astype(np.int64) @ w.astype(np.int64))
        + new.centers[..., None].astype(np.int64) * w.sum(0, dtype=np.int64)
    )
    np.testing.assert_array_equal(rebuilt, direct)
    assert np.abs(direct).max() < 2**24
    assert new.statistics["proposed_additional_carrier_read_bytes"] > 0


@pytest.mark.parametrize("field", ["low", "high", "centers", "steps", "formats"])
def test_direct_query_oracle_rejects_changed_representations(field):
    values = np.full((1, 2, 256), 200, np.float32)
    values[0, 0, :2] = 510
    values[0, 1] = -values[0, 0]
    selected = prepare(values)
    verify_direct(values, selected)
    changed = getattr(selected, field).copy()
    index = (0, 0, 0) if changed.ndim == 3 else (0, 0)
    if field == "steps":
        changed[index] = np.nextafter(changed[index], np.float32(np.inf))
    else:
        changed[index] += 1
    with pytest.raises(AssertionError):
        verify_direct(values, replace(selected, **{field: changed}))
