from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from affine_shared_refinement import prepare as shared_prepare
from endpoint_affine_refinement import prepare
from endpoint_projection_product import multiply


def test_cheap_center_admits_missed_bf16_cluster_without_new_offset_row():
    values = np.array([0] + [251] * 127 + [260] * 127 + [510], np.float32)
    values = values.reshape(1, 1, 256)
    original = prepare(values, endpoint_provider="header")
    selected = prepare(values, endpoint_provider="header", extra_coarse_center=True)
    source = shared_prepare(values)
    assert original.formats.item() == 0
    assert selected.formats.item() == 4
    assert selected.centers.item() == 256
    assert source.coarse.centers.item() != 0
    assert np.count_nonzero(selected.high) == 2
    np.testing.assert_array_equal(selected.full_codes(), source.fine.codes)
    np.testing.assert_array_equal(
        selected.full_codes() * selected.steps[..., None], values
    )
    assert selected.statistics["coarse_center_extra_header_divisions"] == 0
    assert selected.statistics["maximum_coarse_center_counter"] == 2


def test_exhaustive_byte_and_residual_boundaries_match_direct_division():
    # The same expression used by the selector is checked with every b/r pair.
    b = np.repeat(np.arange(-128, 128, dtype=np.int16), 3)
    r = np.tile(np.array([-1, 0, 1], np.int16), 256)
    predicted = np.where(
        (b < -64) | ((b == -64) & (r == -1)),
        -1,
        np.where((b > 64) | ((b == 64) & (r >= 0)), 1, 0),
    )
    expected = (2 * b + r + 128) // 256
    np.testing.assert_array_equal(predicted, expected)
    assert np.abs(predicted).max() == 1


def test_existing_decisions_and_receiving_products_remain_exact():
    rng = np.random.default_rng(815)
    values = rng.normal(3, 5, (1, 24, 256)).astype(np.float32)
    values[0, 0] = np.array([0] + [251] * 127 + [260] * 127 + [510], np.float32)
    values[0, 1] = 200
    values[0, 1, :2] = 510
    values[0, 2] = -values[0, 1]
    values[0, 3] = 0
    original = prepare(values, endpoint_provider="header")
    source = shared_prepare(values)
    selected = prepare(values, endpoint_provider="header", extra_coarse_center=True)
    retained = original.refined
    for field in ("low", "high", "centers", "steps", "formats", "refined"):
        np.testing.assert_array_equal(
            getattr(selected, field)[retained], getattr(original, field)[retained]
        )
    new = selected.refined & ~retained
    assert new.any()
    assert np.all(source.coarse.centers[new] != 0)
    np.testing.assert_array_equal(selected.full_codes()[new], source.fine.codes[new])
    weights = rng.integers(-128, 128, (1, 256, 128), dtype=np.int16).astype(np.int8)
    _, result, _ = multiply(selected, weights, retirement="fp32")
    np.testing.assert_array_equal(
        result, selected.full_codes().astype(np.int64) @ weights.astype(np.int64)
    )


def test_nonboolean_mode_rejected():
    with pytest.raises(ValueError, match="boolean"):
        prepare(np.zeros((1, 1, 8), np.float32), extra_coarse_center=1)


def test_independent_interval_oracle_matches_all_selected_fields():
    from audit_bounded_ltx_endpoint import direct_codes

    rng = np.random.default_rng(116)
    values = rng.uniform(-5, 10, (1, 7, 256)).astype(np.float32)
    values[0, 0] = np.array([0] + [251] * 127 + [260] * 127 + [510], np.float32)
    selected = prepare(values, endpoint_provider="header", extra_coarse_center=True)
    expected = direct_codes(values, extra_coarse_center=True)
    for name in ("low", "high", "centers", "steps", "formats"):
        np.testing.assert_array_equal(getattr(selected, name), expected[name])
