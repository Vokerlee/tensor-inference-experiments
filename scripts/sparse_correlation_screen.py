"""Class-wide dominance screen for a specified sparse quadratic observer.

Classical signed-Laplacian majorization and Gershgorin bounds. Exact integer
arithmetic screens the stored form, not a physical or final-network error.
"""

from fractions import Fraction as F
from functools import reduce
from math import gcd

import numpy as np


def integer_symmetric(values):
    values = np.asarray(values)
    if (values.dtype != np.float64 or values.ndim != 2 or not 1 <= len(values) <= 256
            or values.shape != (len(values), len(values)) or not np.isfinite(values).all()):
        raise ValueError("A bounded square finite binary64 array is required")
    fractions = [[F(float(x)) for x in row] for row in values]
    denominator = max(x.denominator for row in fractions for x in row)
    integers = [[int(x * denominator) for x in row] for row in fractions]
    matrix = [[integers[i][j] + integers[j][i] for j in range(len(values))]
              for i in range(len(values))]
    common = reduce(gcd, (abs(x) for row in matrix for x in row)) or 1
    return [[x // common for x in row] for row in matrix], F(common, 2 * denominator)


def profile(matrix):
    n = len(matrix)
    if not 1 <= n <= 256 or any(len(row) != n for row in matrix):
        raise ValueError("A bounded square integer matrix is required")
    if any(not isinstance(x, (int, np.integer)) for row in matrix for x in row):
        raise ValueError("Integer coefficients are required")
    if any(matrix[i][j] != matrix[j][i] for i in range(n) for j in range(n)):
        raise ValueError("Symmetric coefficients are required")
    gram = np.array(matrix, dtype=object)
    squared = gram @ gram
    b2 = max(sum(abs(int(x)) for x in row) for row in squared)
    totals, prefixes = [], []
    for i, row in enumerate(matrix):
        magnitudes = sorted((abs(int(x)) for j, x in enumerate(row) if i != j), reverse=True)
        prefix = [0]
        for value in magnitudes:
            prefix.append(prefix[-1] + value)
        totals.append(prefix[-1])
        prefixes.append(prefix)
    lower = [min(int(matrix[i][i]) + totals[i] - 2 * prefixes[i][d] for i in range(n))
             for d in range(n)]
    dominated = [value >= 0 and value * value >= b2 for value in lower]
    return dict(dimension=n, scalar_bound_squared=str(b2),
                diagonal=[str(matrix[i][i]) for i in range(n)],
                offdiagonal_absolute_sums=list(map(str, totals)),
                top_edge_prefixes=[list(map(str, row)) for row in prefixes],
                class_lower=list(map(str, lower)), dominated=dominated,
                first_degree_not_excluded=next((d for d, yes in enumerate(dominated) if not yes), None))


def observer_matrix(matrix, edges):
    n = len(matrix)
    edges = list(edges)
    if (len(set(edges)) != len(edges)
            or any(not 0 <= i < j < n for i, j in edges)):
        raise ValueError("Unique canonical undirected edges are required")
    observed = set(edges)
    output = [[0] * n for _ in range(n)]
    for i in range(n):
        output[i][i] = matrix[i][i]
        for j in range(n):
            if j == i:
                continue
            if (min(i, j), max(i, j)) in observed:
                output[i][j] = matrix[i][j]
            else:
                output[i][i] += abs(matrix[i][j])
    return output
