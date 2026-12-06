from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from post_affine_control import encode as coarse_encode
from range_carry_precision import multiply, select
from winograd_precision_control import encode as fine_encode


def prepare(values, threshold=2, gain=1.5):
    return select(
        values,
        coarse_encode(values, mode="zero-point8"),
        fine_encode(values, 9),
        threshold=threshold,
        gain=gain,
    )


def test_range_gate_distinguishes_asymmetric_and_balanced_ranges():
    values = np.array(
        [[[-10, 1, 1, 1, 1, 1, 1, 1], [-10, 10, 1, 1, 1, 1, 1, 1]]], np.float32
    )
    chosen = prepare(values)
    np.testing.assert_array_equal(chosen.refined, [[False, True]])
    assert chosen.statistics["gain_eligible_rows"] == 1
    assert chosen.statistics["proposed_lazy_extra_encoding_values"] == 0


def test_degree_rejection_charges_an_extra_source_encoding_pass():
    values = np.array([[[-10, 10, 1, 1, 1, 1, 1, 1]]], np.float32)
    chosen = prepare(values, threshold=1)
    assert not chosen.refined.any() and chosen.gain_eligible.all()
    assert chosen.statistics["proposed_lazy_total_encoding_values"] == 16
    assert chosen.statistics["proposed_lazy_extra_encoding_values"] == 8


def test_one_sided_range_keeps_the_same_fine_grid_without_sparse_carries():
    values = np.arange(8, dtype=np.float32).reshape(1, 1, 8)
    chosen = prepare(values, threshold=8, gain=1.25)
    fine = fine_encode(values, 9)
    assert not chosen.refined.any()
    np.testing.assert_array_equal(chosen.steps, fine.steps)
    np.testing.assert_array_equal(chosen.codes + chosen.centers[..., None], fine.codes)


def test_zero_rows_generate_no_fine_trial_and_no_correction():
    chosen = prepare(np.zeros((1, 2, 8), np.float32))
    assert chosen.statistics["proposed_lazy_total_encoding_values"] == 0
    result, integer, work = multiply(chosen, np.ones((1, 8, 2), np.int8), threshold=2)
    assert not result.any() and not integer.any()
    assert work["issued_vectors"] == work["offset_correction_vectors"] == 0


@pytest.mark.parametrize("gain", (1.0, 1.25, 1.5, 1.75))
def test_mixed_integer_retirement_matches_exact_direct_dot(gain):
    generator = np.random.default_rng(128)
    source = generator.standard_normal((2, 4, 24), dtype=np.float32)
    weights = generator.integers(-127, 128, size=(2, 24, 131), dtype=np.int16).astype(
        np.int8
    )
    chosen = prepare(source, threshold=8, gain=gain)
    part, actual, work = multiply(chosen, weights, threshold=8)
    wide = chosen.codes.astype(np.int64) + chosen.centers[..., None]
    expected = (wide @ weights.astype(np.int64)).astype(np.int32)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(
        part, expected.astype(np.float32) * chosen.steps[..., None]
    )
    assert work["matrix_high_vectors"] == 0
