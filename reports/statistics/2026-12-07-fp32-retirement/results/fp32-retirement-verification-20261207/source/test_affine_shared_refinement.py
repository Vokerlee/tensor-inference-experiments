from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from affine_shared_refinement import prepare
from post_affine_control import encode
from range_carry_precision import multiply


@pytest.mark.parametrize("exponent", [-110, -30, 0, 90])
def test_coarse_exactly_reproduces_original_division_contract(exponent):
    rng = np.random.default_rng(42)
    values = np.ldexp(rng.normal(size=(2, 13, 256)).astype(np.float32), exponent)
    values[:, 0] = 0
    values[:, 1] = abs(values[:, 1])
    prepared = prepare(values)
    old = encode(values, mode="zero-point8")
    for key in ("codes", "steps", "centers"):
        np.testing.assert_array_equal(getattr(prepared.coarse, key), getattr(old, key))
    np.testing.assert_array_equal(
        prepared.fine.codes,
        np.rint(2 * (values / old.steps[..., None])).astype(np.int32),
    )
    assert prepared.statistics["fp32_source_divisions"] == values.size
    assert prepared.statistics["integer_query_values"] == 2 * values.size


@pytest.mark.parametrize("sign", [-1, 1])
def test_magnitude_two_sparse_high_is_legal_and_exact(sign):
    values = np.zeros((1, 2, 8), np.float32)
    values[0, 0, 0] = sign * 255
    prepared = prepare(values)
    assert prepared.selection.refined[0, 0]
    assert not prepared.selection.refined[0, 1]
    assert prepared.statistics["magnitude_two_high_entries"] == 1
    assert prepared.statistics["maximum_selected_magnitude"] == 510
    weights = (
        np.random.default_rng(2)
        .integers(-128, 128, (1, 8, 128), dtype=np.int16)
        .astype(np.int8)
    )
    _, integer, work = multiply(prepared.selection, weights, threshold=4)
    exact_codes = prepared.selection.codes + prepared.selection.centers[..., None]
    expected = exact_codes.astype(np.int64) @ weights.astype(np.int64)
    np.testing.assert_array_equal(integer, expected)
    assert work["maximum_sparse_coefficient"] == 2
    assert work["matrix_high_vectors"] == 0


def test_dense_high_falls_back_to_unchanged_affine_coarse():
    values = np.full((1, 1, 256), 1.0, np.float32)
    prepared = prepare(values)
    assert not prepared.selection.refined.any()
    np.testing.assert_array_equal(prepared.selection.codes, prepared.coarse.codes)
    np.testing.assert_array_equal(prepared.selection.centers, prepared.coarse.centers)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_nonfinite_input_is_rejected(invalid):
    values = np.zeros((1, 1, 8), np.float32)
    values[0, 0, 0] = invalid
    with pytest.raises(ValueError):
        prepare(values)


def test_subnormal_half_step_has_an_explicit_fallback_boundary():
    values = np.zeros((1, 1, 8), np.float32)
    values[0, 0, 0] = np.finfo(np.float32).tiny * 255
    with pytest.raises(ValueError, match="coarse fallback"):
        prepare(values)
