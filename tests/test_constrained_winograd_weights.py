from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from constrained_winograd_weights import (
    G,
    L,
    SIGNS,
    Z,
    containing_steps,
    recover_spatial,
    round_filters,
    rounding_classes,
)


def test_exact_transform_image_and_exhaustive_margin_inventory():
    exact = [[Fraction(float(x)) for x in row] for row in G]
    assert [
        [sum(int(L[i, k]) * exact[k][j] for k in range(4)) for j in range(3)]
        for i in range(3)
    ] == np.eye(3).tolist()
    assert [sum(int(Z[k]) * exact[k][j] for k in range(4)) for j in range(3)] == [0] * 3
    classes = rounding_classes()
    assert sum(len(pair[0]) for pair in classes.values()) == 65536
    assert len(classes[(2,) * 8][0]) == 90
    for margins, (masks, _) in classes.items():
        assert np.all(np.concatenate((masks.sum(2), masks.sum(1)), axis=1) == margins)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rounding_preserves_both_null_constraints_and_exact_spatial_operator(seed):
    weights = np.random.default_rng(seed).normal(size=(37, 3, 3)).astype(np.float32)
    transformed = G @ weights.astype(np.float64) @ G.T
    steps = containing_steps(np.abs(transformed).max((1, 2)))
    actual = round_filters(weights, steps)
    u = actual.transformed.astype(np.int64)
    assert not np.any(u @ Z) and not np.any(Z @ u)
    np.testing.assert_array_equal(G @ actual.spatial @ G.T, u)
    # Verify exact rational floor/ceil membership independently of float floors.
    for n in range(len(weights)):
        for i in range(4):
            for j in range(4):
                value = sum(
                    Fraction(float(G[i, a]))
                    * Fraction(float(weights[n, a, b]))
                    * Fraction(float(G[j, b]))
                    for a in range(3)
                    for b in range(3)
                )
                value = value * int(SIGNS[i, j]) / Fraction(float(steps[n]))
                code = int(u[n, i, j] * SIGNS[i, j])
                assert value.numerator // value.denominator <= code
                assert code <= -((-value.numerator) // value.denominator)
    assert sum(actual.statistics["admissible_candidates_histogram"].values()) == 37


def test_minimum_spatial_sse_within_the_declared_rounding_family():
    weight = np.array(
        [[[1.25, -0.375, 0.125], [0.5, -0.75, 0.875], [0.25, -0.5, 1]]], np.float32
    )
    steps = np.array([0.125], np.float32)
    actual = round_filters(weight, steps)
    v = (G @ (weight.astype(np.float64) / steps[:, None, None]) @ G.T) * SIGNS
    floor = np.floor(v[0]).astype(np.int64)
    key = tuple(-np.r_[floor.sum(1), floor.sum(0)])
    masks, _ = rounding_classes()[key]
    costs = []
    for mask in masks:
        if np.any((v[0] == floor) & (mask != 0)):
            continue
        candidate = L @ ((floor + mask) * SIGNS) @ L.T
        costs.append(np.sum((candidate - weight[0] / steps[0]) ** 2))
    assert np.sum((actual.spatial[0] - weight[0] / steps[0]) ** 2) == min(costs)


def test_zero_integral_ties_and_endpoints_have_no_spurious_rounding():
    weight = np.zeros((2, 3, 3), np.float32)
    weight[1, 0, 0] = 127
    actual = round_filters(weight, np.ones(2, np.float32))
    assert not np.any(actual.spatial[0])
    assert actual.transformed[1, 0, 0] == 127
    assert actual.statistics["exact_boundary_entries"] >= 16
    bad = actual.transformed.copy()
    bad[0, 0, 0] = 1
    with pytest.raises(ValueError, match="null"):
        recover_spatial(bad)


def test_invalid_scale_and_nonfinite_data_fail_explicitly():
    weights = np.ones((1, 3, 3), np.float32)
    for step in (0, 1e-40, 0.0001, np.inf):
        with pytest.raises(ValueError):
            round_filters(weights, np.array([step], np.float32))
    weights[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        round_filters(weights, np.ones(1, np.float32))


def test_all_sixteen_input_impulses_match_direct_convolution_exactly():
    weight = np.random.default_rng(42).normal(size=(9, 3, 3)).astype(np.float32)
    steps = containing_steps(np.abs(G @ weight.astype(np.float64) @ G.T).max((1, 2)))
    prepared = round_filters(weight, steps)
    b = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], np.int64)
    a = np.array([[1, 1, 1, 0], [0, 1, -1, -1]], np.int64)
    for r in range(4):
        for s in range(4):
            impulse = np.zeros((4, 4), np.int64)
            impulse[r, s] = 1
            output = a @ ((b @ impulse @ b.T) * prepared.transformed) @ a.T
            direct = np.array(
                [
                    [
                        np.sum(
                            impulse[p : p + 3, q : q + 3] * prepared.spatial,
                            axis=(-2, -1),
                        )
                        for q in range(2)
                    ]
                    for p in range(2)
                ]
            )
            np.testing.assert_array_equal(output, direct.transpose(2, 0, 1))


def test_independent_rounding_can_leave_the_filter_image():
    weight = np.random.default_rng(3).normal(size=(1, 3, 3)).astype(np.float32)
    transformed = G @ weight.astype(np.float64) @ G.T
    steps = containing_steps(np.abs(transformed).max((1, 2)))
    independently_rounded = np.rint(transformed / steps[:, None, None]).astype(np.int64)
    assert np.any(independently_rounded @ Z) or np.any(Z @ independently_rounded)
    with pytest.raises(ValueError, match="null"):
        recover_spatial(independently_rounded)
