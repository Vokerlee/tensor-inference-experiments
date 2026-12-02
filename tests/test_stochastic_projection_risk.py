"""Check physical tails, safe quadratic terms, centering and panel probabilities."""

from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stochastic_projection_risk import (
    accept,
    current_gate,
    deterministic_bound,
    estimate,
    prepare_geometry,
    rounding_proxy,
)


def test_tail_geometry_bounds_exact_quadratic_forms():
    rng = np.random.default_rng(8149)
    weight = rng.standard_normal((7, 5))
    gate = np.array([-0.2, 0.4, 1, -0.7, 0.3])
    geometry = prepare_geometry(weight, group_size=3, panel_width=2)
    assert geometry.panel_frobenius_squared.shape == (3, 3)
    live = current_gate(geometry, gate)
    steps = np.array([[0.25, 0.5, 1], [0.125, 1, 0.25]])
    proxy = rounding_proxy(steps, np.ones_like(steps, dtype=bool))
    bounds = estimate(proxy, live)
    for row in range(2):
        d = np.repeat(proxy[row], 3)[:7]
        for panel, left in enumerate(range(0, 5, 2)):
            matrix = (weight[:, left : left + 2] * gate[left : left + 2]) * np.sqrt(d)[
                :, None
            ]
            exact = matrix.T @ matrix
            assert np.trace(exact) <= bounds.trace_upper[row, panel]
            assert np.linalg.eigvalsh(exact)[-1] <= bounds.spectral_upper[row, panel]


def test_union_bound_matches_separate_panels_with_divided_alpha():
    weight = np.array([[1.0, 2.0], [-3.0, 0.5]])
    gate = np.array([0.5, 2.0])
    proxy = np.array([[0.1, 0.2]])
    combined = estimate(
        proxy,
        current_gate(
            prepare_geometry(weight, group_size=1, panel_width=1), gate, alpha=0.01
        ),
    )
    for column in range(2):
        single = estimate(
            proxy,
            current_gate(
                prepare_geometry(weight[:, column : column + 1], group_size=1),
                gate[column : column + 1],
                alpha=0.005,
            ),
        )
        np.testing.assert_array_equal(
            single.finite_squared[:, 0], combined.finite_squared[:, column]
        )


def test_zero_source_and_zero_gate_allow_exact_zero_residual():
    geometry = prepare_geometry(np.eye(3), group_size=2, panel_width=2)
    steps = np.ones((2, 2))
    inactive = rounding_proxy(steps, np.zeros_like(steps, dtype=bool))
    bounds = estimate(inactive, current_gate(geometry, np.ones(3)))
    assert accept(bounds, np.zeros((2, 2)), 0).all()
    active = rounding_proxy(steps, np.ones_like(steps, dtype=bool))
    bounds = estimate(active, current_gate(geometry, np.zeros(3)))
    assert accept(bounds, np.zeros((2, 2)), 0).all()
    positive = estimate(active, current_gate(geometry, np.ones(3)))
    assert not accept(positive, np.zeros((2, 2)), 0.1).any()


def test_finite_probability_bias_allowance_bounds_enumerated_means():
    source = np.array([0.2, -0.3, 1.7])
    weight = np.array([[1.0, -2.0], [3.0, 0.5], [-1.0, 4.0]])
    gate = np.array([0.6, -1.2])
    scales = np.ones((1, 3))
    geometry = prepare_geometry(weight, group_size=1, panel_width=2)
    bounds = estimate(
        rounding_proxy(scales, np.ones_like(scales, dtype=bool)),
        current_gate(geometry, gate),
        random_bits=2,
    )
    floor = np.floor(source)
    probabilities = np.rint((source - floor) * 4) / 4
    mean = np.zeros(2)
    for choices in product((0, 1), repeat=3):
        choices = np.array(choices)
        p = np.prod(np.where(choices, probabilities, 1 - probabilities))
        mean += p * (((floor + choices - source) @ weight) * gate)
    assert np.square(mean).sum() <= bounds.bias_squared_upper[0, 0]


@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_invalid_geometry_dimensions_rejected(bad):
    with pytest.raises(ValueError):
        prepare_geometry(np.eye(2), group_size=bad)


def test_invalid_live_statistics_rejected():
    geometry = prepare_geometry(np.eye(2), group_size=1)
    with pytest.raises(ValueError):
        current_gate(geometry, np.ones(2), alpha=0)
    with pytest.raises(ValueError):
        current_gate(geometry, np.ones(3))
    with pytest.raises(ValueError):
        rounding_proxy(np.ones((1, 2)), np.ones((1, 2)))
    with pytest.raises(ValueError):
        rounding_proxy(np.array([[np.inf, 1]]), np.ones((1, 2), bool))
    with pytest.raises(ValueError):
        estimate(np.ones((1, 3)), current_gate(geometry, np.ones(2)))
    bounds = estimate(np.ones((1, 2)), current_gate(geometry, np.ones(2)))
    with pytest.raises(ValueError):
        accept(bounds, np.ones((1, 2)), 0.1)


def test_deterministic_baseline_bounds_every_error_without_rounding_assumptions():
    weight = np.array([[1.0, -2.0, 0.5], [3.0, 1.0, -1.0]])
    gates = np.array([-0.5, 1.2, 2.0])
    errors = np.array([[0.2, -0.3], [0.0, 0.0]])
    geometry = prepare_geometry(weight, group_size=1, panel_width=2)
    live = current_gate(geometry, gates)
    actual = (errors @ weight) * gates
    bound = deterministic_bound(np.square(errors).sum(axis=1), live)
    assert np.all(np.square(actual[:, :2]).sum(axis=1) <= bound[:, 0])
    assert np.all(np.square(actual[:, 2:]).sum(axis=1) <= bound[:, 1])
    assert not bound[1].any()
    with pytest.raises(ValueError):
        deterministic_bound(np.array([-1.0]), live)
