from itertools import combinations, product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sparse_correlation_screen import integer_symmetric, observer_matrix, profile


def quadratic(matrix, x):
    return sum(x[i] * matrix[i][j] * x[j] for i in range(len(x)) for j in range(len(x)))


def test_all_small_graphs_and_residuals():
    gram = [[5, 2, -1, 0], [2, 6, 1, -2], [-1, 1, 4, 1], [0, -2, 1, 7]]
    table = profile(gram)
    possible_edges = list(combinations(range(4), 2))
    for mask in range(64):
        edges = [edge for i, edge in enumerate(possible_edges) if mask >> i & 1]
        observed = observer_matrix(gram, edges)
        degree = max(sum(i in edge for edge in edges) for i in range(4))
        for x in product((-1, 0, 1), repeat=4):
            value, upper = quadratic(gram, x), quadratic(observed, x)
            square = sum(v * v for v in x)
            assert upper >= value
            assert upper >= int(table["class_lower"][degree]) * square
            assert value * value <= int(table["scalar_bound_squared"]) * square * square


def test_exact_dyadic_symmetrization_and_zero_form():
    g, unit = integer_symmetric(np.array([[0.5, 0.25], [0.0, -1.0]]))
    assert g == [[4, 1], [1, -8]] and unit.numerator == 1 and unit.denominator == 8
    assert profile([[0, 0], [0, 0]])["dominated"] == [True, True]


def test_matching_changes_information_with_fixed_diagonal():
    g = [[1, 1], [1, 1]]
    assert profile(g)["dominated"] == [True, False]
    assert quadratic(observer_matrix(g, []), [1, -1]) == 4
    assert quadratic(observer_matrix(g, [(0, 1)]), [1, -1]) == 0


def test_invalid_domains_are_rejected():
    for g in ([], [[1, 2], [0, 1]], [[1.0]]):
        with pytest.raises(ValueError):
            profile(g)
    with pytest.raises(ValueError):
        integer_symmetric(np.array([[np.inf]]))
    for edges in ([(0, 0)], [(1, 0)], [(0, 1), (0, 1)]):
        with pytest.raises(ValueError):
            observer_matrix([[1, 0], [0, 1]], edges)
