"""Exact small-domain checks for the declared quadratic observer class."""

from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sparse_correlation_caps import relative_caps


def tables(matrix):
    prefixes = []
    for i, row in enumerate(matrix):
        prefix = [0]
        for value in sorted((abs(x) for j, x in enumerate(row) if i != j), reverse=True):
            prefix.append(prefix[-1] + value)
        prefixes.append(prefix)
    return relative_caps([row[i] for i, row in enumerate(matrix)],
                         [row[-1] for row in prefixes], prefixes)


def test_all_graphs_residuals_and_unchanged_control_bank():
    matrix = [[9, 2, -1, 0], [2, 8, 3, -2], [-1, 3, 10, 1], [0, -2, 1, 7]]
    result = tables(matrix)
    possible_edges = list(combinations(range(4), 2))
    for mask in product((False, True), repeat=6):
        edges = [edge for edge, yes in zip(possible_edges, mask, strict=True) if yes]
        degree = max(sum(i in edge for edge in edges) for i in range(4))
        alpha = F(result["remaining_factors"][degree])
        for r in product((-1, 0, 1), repeat=4):
            base = sum(int(result["baseline_diagonal"][i]) * r[i] ** 2 for i in range(4))
            observed = sum(2 * matrix[i][j] * r[i] * r[j]
                           - abs(matrix[i][j]) * (r[i] ** 2 + r[j] ** 2) for i, j in edges)
            bound = max(0, base + observed)
            true = sum(matrix[i][j] * r[i] * r[j] for i in range(4) for j in range(4))
            scalar = 16 * sum(x * x for x in r)
            assert true <= bound <= base
            assert bound >= alpha * base
            assert min(bound, scalar) >= alpha * min(base, scalar)


def test_zero_rows_singletons_and_sharp_matching():
    assert tables([[0]])["remaining_factors"] == ["1"]
    assert tables([[3]])["squared_improvement_caps"] == ["0"]
    result = tables([[1, 1], [1, 1]])
    assert result["squared_improvement_caps"] == ["0", "1"]
    # r=(1,-1) has U0=4 and exact matching observer U1=0: cap one is sharp.
    assert F(result["remaining_factors"][1]) * 4 == 0
    assert tables([[0, 0], [0, 3]])["row_ratios"][0] == ["0", "0"]


def test_degree_monotonicity_and_nonpositive_forms():
    result = tables([[4, 3, -1], [3, 5, 2], [-1, 2, 4]])
    caps = list(map(F, result["squared_improvement_caps"]))
    assert caps == sorted(caps)
    # Negative true quadratic values do not invalidate the clipped algebra.
    assert tables([[-1, 2], [2, 1]])["squared_improvement_caps"] == ["0", "1"]


def test_invalid_domains_fail_closed():
    bad = [([], [], []), ([1], [0], [[1]]), ([1.0], [0], [[0]]),
           ([-1], [0], [[0]]), ([-1, 1], [1, 1], [[0, 1], [0, 1]]),
           ([1, 1, 1], [3, 3, 3], [[0, 1, 3]] * 3),
           ([1, 1], [1, 1], [[0, -1], [0, 1]])]
    for args in bad:
        with pytest.raises(ValueError):
            relative_caps(*args)
