"""Independent brute centers and vertex LP checks for the range controller."""

from itertools import combinations, product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coherent_affine_range import RangeSummary, centers, observe, plan


def header(points):
    r, i = np.asarray(points, np.float64).T
    z = r + i
    return RangeSummary(
        float(r.min()),
        float(r.max()),
        float(i.min()),
        float(i.max()),
        float(z.min()),
        float(z.max()),
    )


def allowed(h, a, b, step, guard):
    return (
        max(
            abs(h.r_min / step - a),
            abs(h.r_max / step - a),
            abs(h.v_min / step - b),
            abs(h.v_max / step - b),
            abs(h.z_min / step - a - b),
            abs(h.z_max / step - a - b),
        )
        <= guard
    )


def test_integer_interval_feasibility_matches_exhaustive_bounded_centers():
    rng = np.random.default_rng(2169)
    for _ in range(500):
        h = header(rng.integers(-16, 17, (7, 2)) / 4)
        guard = int(rng.integers(1, 8))
        bound = int(rng.integers(0, 5))
        step = float(2.0 ** int(rng.integers(-3, 4)))
        candidates = [
            (a, b)
            for a, b in product(range(-bound, bound + 1), repeat=2)
            if allowed(h, a, b, step, guard)
        ]
        actual = centers(h, step, guard=guard, bound=bound)
        assert (actual is not None) == bool(candidates)
        if actual is not None:
            assert actual in candidates
            assert sum(v != 0 for v in actual) == min(
                sum(v != 0 for v in p) for p in candidates
            )


def test_continuous_formula_matches_independent_vertex_linear_program():
    # Variables are (center_r,center_i,radius). Independently enumerate feasible
    # intersections of three of seven halfspaces; no center interval code used.
    matrix = np.asarray(
        [
            [1, 0, 1],
            [-1, 0, 1],
            [0, 1, 1],
            [0, -1, 1],
            [1, 1, 1],
            [-1, -1, 1],
            [0, 0, 1],
        ],
        np.float64,
    )
    rng = np.random.default_rng(2170)
    for _ in range(100):
        h = header(rng.integers(-16, 17, (6, 2)))
        bounds = np.asarray(
            [h.r_max, -h.r_min, h.v_max, -h.v_min, h.z_max, -h.z_min, 0], np.float64
        )
        vertices = []
        for rows in combinations(range(7), 3):
            try:
                value = np.linalg.solve(matrix[list(rows)], bounds[list(rows)])
            except np.linalg.LinAlgError:
                continue
            if np.all(matrix @ value >= bounds - 1e-10):
                vertices.append(value[2])
        assert min(vertices) == pytest.approx(h.continuous_radius(), abs=1e-10)


def test_joint_center_can_fit_a_step_rejected_by_component_midpoints():
    h = header([(0, 0), (2, 0), (0, 2)])
    assert h.continuous_radius() == pytest.approx(4 / 3)
    assert centers(h, 1, guard=2, bound=3, method="joint") == (0, 0)
    assert centers(h, 1, guard=1, bound=3, method="joint") is None
    # Scale the same triangle to a power-of-two threshold with integer centers.
    h = header([(0, 0), (8, 0), (0, 8)])
    assert centers(h, 1, guard=6, bound=8, method="joint") is not None
    assert centers(h, 1, guard=6, bound=8, method="midpoint") is None


@pytest.mark.parametrize("sign", [-1, 1])
def test_planned_pot_step_is_minimal_among_declared_normal_scales(sign):
    rng = np.random.default_rng(2171)
    values = (
        rng.standard_normal((16, 256), dtype=np.float32)
        + 1j * rng.standard_normal((16, 256), dtype=np.float32)
    ).astype(np.complex64)
    for h in observe(values, sign):
        result = plan(h)
        assert centers(h, result["step"]) == result["centers"]
        assert centers(h, result["step"] / 2) is None
        assert result["scalar_candidate_checks"] <= 4


def test_zero_rows_use_explicit_unit_step_and_invalid_ranges_reject():
    h = observe(np.zeros((1, 1), np.complex64))[0]
    assert plan(h)["step"] == 1 and plan(h)["centers"] == (0, 0)
    with pytest.raises(ValueError):
        RangeSummary(1, 0, 0, 0, 0, 0)
    with pytest.raises(ValueError):
        observe(np.ones((1, 257), np.complex64))
