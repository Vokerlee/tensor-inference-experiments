"""Untrusted, bounded binary64 proposals for subsequent exact validation."""

import math


def jacobi(matrix: list[list[int]]) -> tuple[list[list[float]], list[dict]]:
    size = len(matrix)
    a = [[float(value) for value in row] for row in matrix]
    q = [[float(i == j) for j in range(size)] for i in range(size)]
    records = []
    for sweep in range(8):
        threshold = max(abs(a[i][i]) for i in range(size)) * 2.0**-45
        rotations = 0
        for p in range(size - 1):
            for r in range(p + 1, size):
                off = a[p][r]
                if abs(off) <= threshold:
                    continue
                tau = (a[r][r] - a[p][p]) / (2 * off)
                t = math.copysign(1.0, tau) / (abs(tau) + math.hypot(1.0, tau))
                c = 1.0 / math.sqrt(1 + t * t)
                s = t * c
                a[p][p] -= t * off
                a[r][r] += t * off
                a[p][r] = a[r][p] = 0.0
                for i in range(size):
                    if i != p and i != r:
                        old_p, old_r = a[i][p], a[i][r]
                        a[i][p] = a[p][i] = c * old_p - s * old_r
                        a[i][r] = a[r][i] = s * old_p + c * old_r
                    old_p, old_r = q[i][p], q[i][r]
                    q[i][p], q[i][r] = c * old_p - s * old_r, s * old_p + c * old_r
                rotations += 1
        records.append({"sweep": sweep, "rotations": rotations,
                        "threshold_hex": threshold.hex(),
                        "off_diagonal_max_hex": max(
                            (abs(a[i][j]) for i in range(size) for j in range(i)),
                            default=0.0).hex()})
    return q, records


def panel_vectors(g: list[list[int]]) -> list[list[float]]:
    size = len(g)
    scale = float(max(abs(g[i][i]) for i in range(size))) or 1.0
    matrix = [[value / scale for value in row] for row in g]
    result = []
    for seed in range(2):
        vector = [1.0 if seed == 0 or ((i * 13 + 7) % 17) < 8 else -1.0
                  for i in range(size)]
        for _ in range(16):
            product = [sum(a * b for a, b in zip(row, vector, strict=True))
                       for row in matrix]
            norm = math.sqrt(sum(x * x for x in product))
            if norm:
                vector = [x / norm for x in product]
        result.append(vector)
    return result
