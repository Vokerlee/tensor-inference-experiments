from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_compatible_winograd_weights import (
    check_controlled,
    exact_floors,
    feasible_masks,
    SIGN,
    pooled_metrics,
)
from constrained_winograd_weights import G, containing_steps, round_filters


def test_independent_exact_audit_accepts_valid_filter_and_rejects_null_corruption():
    weights = np.random.default_rng(16).normal(size=(7, 3, 3)).astype(np.float32)
    steps = containing_steps(np.abs(G @ weights.astype(np.float64) @ G.T).max((1, 2)))
    result = round_filters(weights, steps)
    assert sum(check_controlled(weights, steps, result.transformed).values()) == 7
    corrupted = result.transformed.copy()
    corrupted[0, 0, 0] += 1
    with pytest.raises(AssertionError):
        check_controlled(weights, steps, corrupted)


def test_feasible_but_inferior_rounding_is_rejected():
    weights = np.random.default_rng(55).normal(size=(1, 3, 3)).astype(np.float32)
    steps = containing_steps(np.abs(G @ weights.astype(np.float64) @ G.T).max((1, 2)))
    result = round_filters(weights, steps)
    floor, integral = exact_floors(weights[0], steps[0])
    masks = feasible_masks(tuple(-np.r_[floor.sum(1), floor.sum(0)]))
    for mask in masks:
        if np.any(mask.astype(bool) & integral):
            continue
        candidate = ((floor + mask) * SIGN).astype(np.int8)[None]
        if np.array_equal(candidate, result.transformed):
            continue
        with pytest.raises(AssertionError):
            check_controlled(weights, steps, candidate)
        return
    raise AssertionError("test needs a distinct feasible candidate")


def test_pooled_nonnegative_metrics_keep_small_layers_in_the_declared_sum():
    magnitudes = [1e16, 1.0, 1.0]
    rows = [
        dict(
            sum_squared_error=x,
            reference_squared_energy=1e16,
            recovered_kernel_mismatch_sse=x,
            incompatible_filters=1,
        )
        for x in magnitudes
    ]
    actual = pooled_metrics(rows)
    from fractions import Fraction

    exact = float(sum(Fraction(x) for x in magnitudes))
    assert actual["sum_squared_error"] == exact
    assert actual["recovered_kernel_mismatch_sse"] == exact
    assert actual["incompatible_filters"] == 3
