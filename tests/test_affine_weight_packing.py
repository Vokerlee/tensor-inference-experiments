"""Validate complete bank maps and conditional weight-only eligibility."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from affine_weight_packing import (
    Eligibility,
    bank_preserving_order,
    column_eligibility,
    ideal_union_cost,
    window_eligibility,
)


@pytest.mark.parametrize("columns", [1, 127, 128, 129, 255, 256, 511])
def test_maps_preserve_each_bank_and_exact_column_coverage(columns):
    rng = np.random.default_rng(60698)
    good = rng.random((3, columns)) > 0.3
    order = bank_preserving_order(good)
    padded_width = order.shape[1] * 128
    assert np.all(order % 128 == np.arange(128))
    assert np.all(np.sort(order.reshape(3, -1), axis=1) == np.arange(padded_width))
    padded = np.ones((3, padded_width), dtype=bool)
    padded[:, :columns] = good
    possible = padded.reshape(3, -1, 128).sum(axis=1).min(axis=1)
    assert np.array_equal(window_eligibility(good, order).sum(axis=1), possible)


def test_one_bad_column_per_bank_can_poison_all_original_windows():
    good = np.ones((1, 256), dtype=bool)
    good[0, 0] = False
    good[0, 129] = False
    identity = np.arange(256).reshape(1, 2, 128)
    packed = bank_preserving_order(good)
    assert window_eligibility(good, identity).sum() == 0
    assert window_eligibility(good, packed).sum() == 1


def test_global_eligible_column_count_does_not_imply_a_bank_legal_window():
    good = np.ones((1, 256), dtype=bool)
    good[0, [0, 128]] = False
    assert good.sum() >= 128
    assert not window_eligibility(good, bank_preserving_order(good)).any()


def test_partial_window_dummy_columns_do_not_block_affine_eligibility():
    good = np.ones((1, 129), dtype=bool)
    assert window_eligibility(good, bank_preserving_order(good)).all()


def test_full_int8_constant_weights_have_legal_affine_offsets():
    codes = np.full((3, 256, 129), 127, dtype=np.int8)
    flags = column_eligibility(codes)
    assert flags.affine.all()
    assert not flags.ordinary_four.any()
    assert not flags.five.any()
    costs = ideal_union_cost(flags, bank_preserving_order(flags.affine))
    assert np.all(costs == 4)


def test_mixed_sign_column_violates_affine_transform_span():
    codes = np.full((3, 128, 2), 127, dtype=np.int8)
    codes[:, 0, 0] = -127
    flags = column_eligibility(codes, 128)
    assert flags.affine.tolist() == [[False, True]]


def test_affine_order_is_not_necessarily_optimal_for_mixed_path_cost():
    affine = np.array([[False, False, True, False]])
    five = np.array([[True, True, False, False]])
    flags = Eligibility(affine, np.zeros_like(affine), five)
    original = np.arange(4).reshape(1, 2, 2)
    packed = bank_preserving_order(affine, capacity=2)
    assert ideal_union_cost(flags, original).tolist() == [[5, 6]]
    assert ideal_union_cost(flags, packed).tolist() == [[6, 6]]


def test_repeated_map_is_rejected():
    good = np.ones((1, 129), dtype=bool)
    repeated = np.zeros((1, 2, 128), dtype=np.int64)
    with pytest.raises(ValueError, match="exactly once"):
        window_eligibility(good, repeated)


@pytest.mark.parametrize("capacity", [0, -1, True])
def test_invalid_capacity_rejected(capacity):
    with pytest.raises(ValueError):
        bank_preserving_order(np.ones((1, 1), dtype=bool), capacity)
