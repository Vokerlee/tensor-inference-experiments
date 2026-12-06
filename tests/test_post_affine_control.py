from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from post_affine_control import encode, multiply, weight_sums


def test_zero_point_zero_range_does_not_create_spurious_work():
    e = encode(np.zeros((1, 2, 8), np.float32), mode="zero-point8")
    assert not np.any(e.codes) and not np.any(e.centers)
    assert np.all(e.steps == 1)
    output, _, _, _, counts = multiply(e, np.ones((1, 8, 3), np.int8))
    assert not np.any(output)
    assert counts["matrix_vectors"] == counts["correction_vectors"] == 0


def test_constant_free_offset_needs_sum_correction_even_when_all_codes_are_zero():
    e = encode(np.full((1, 2, 8), 3.5, np.float32), mode="free-offset8")
    assert not np.any(e.codes) and np.all(e.offsets == 3.5)
    output, _, _, sums, counts = multiply(e, np.full((1, 8, 3), 2, np.int8))
    np.testing.assert_array_equal(output, np.full((1, 2, 3), 56, np.float32))
    assert sums.dtype == np.int16
    assert counts["matrix_vectors"] == 0 and counts["correction_vectors"] == 2


def test_integer_zero_point_represents_source_zero_exactly():
    values = np.array([[[0, -0.5, 1, 4, 8, 0, 0, -2]]], np.float32)
    e = encode(values, mode="zero-point8")
    assert e.centers.dtype == np.int16
    assert np.all((e.codes.astype(np.int32) + e.centers[..., None])[values == 0] == 0)
    assert np.all(e.reconstructed()[values == 0] == 0)


@pytest.mark.parametrize("mode", ["free-offset8", "zero-point8"])
def test_signed_reduction_and_partial_n_tail_match_declared_retirement(mode):
    g = np.random.default_rng(42)
    values = g.standard_normal((2, 3, 24), dtype=np.float32)
    w = g.integers(-128, 128, size=(2, 24, 131), dtype=np.int16).astype(np.int8)
    e = encode(values, mode=mode)
    out, dot, merged, sums, counts = multiply(e, w)
    if mode == "free-offset8":
        expected = dot.astype(np.float32) * e.steps[..., None]
        expected += sums[:, None].astype(np.float32) * e.offsets[..., None]
    else:
        expected = merged.astype(np.float32) * e.steps[..., None]
    np.testing.assert_array_equal(out, expected)
    assert counts["prepared_weight_sum_padded_bytes"] == 2 * 2 * 256


def test_general_signed_i8_weight_sums_fit_i16_endpoints():
    weights = np.empty((1, 256, 2), np.int8)
    weights[:, :, 0] = -128
    weights[:, :, 1] = 127
    np.testing.assert_array_equal(weight_sums(weights), [[-32768, 32512]])


def test_nonfinite_values_are_not_silently_encoded():
    values = np.zeros((1, 1, 8), np.float32)
    values[0, 0, 0] = np.inf
    with pytest.raises(ValueError):
        encode(values, mode="free-offset8")
