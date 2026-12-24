"""Exact coefficient and address tests for the three-axis inverse."""
from fractions import Fraction
from itertools import permutations, product
from math import lcm, prod


CODES = tuple(product(range(4), repeat=3))
CORNERS = tuple(product(range(2), repeat=3))
VECTORS = ((1, 0), (0, 1), (1, 1), (1, -1))
A = ((2, 1, 1, 0), (0, 1, -1, -2))


def inverse_columns():
    return [[prod(A[i][t] for i, t in zip(out, p)) for out in CORNERS] for p in CODES]


def tensor_rows(words):
    return [[prod(VECTORS[q][s] for q, s in zip(word, site)) for site in CORNERS]
            for word in words]


def matvec(matrix, vector):
    return [sum(a * x for a, x in zip(row, vector, strict=True)) for row in matrix]


def inverse_scaled(matrix):
    n = len(matrix)
    aug = [[Fraction(x) for x in row] + [Fraction(j == i) for j in range(n)]
           for i, row in enumerate(matrix)]
    for j in range(n):
        pivot = next((i for i in range(j, n) if aug[i][j]), None)
        if pivot is None:
            return None
        aug[j], aug[pivot] = aug[pivot], aug[j]
        scale = aug[j][j]
        aug[j] = [x / scale for x in aug[j]]
        for k in range(n):
            if k != j and aug[k][j]:
                aug[k] = [a - aug[k][j] * b for a, b in zip(aug[k], aug[j])]
    divisor = lcm(*(x.denominator for row in aug for x in row[n:]))
    return divisor, [[int(x * divisor) for x in row[n:]] for row in aug]


def determinant(matrix):
    rows = [r[:] for r in matrix]
    prev = 1
    n = len(matrix)
    for i in range(n - 1):
        pivot = next((j for j in range(i, n) if rows[j][i]), None)
        if pivot is None:
            return 0
        rows[i], rows[pivot] = rows[pivot], rows[i]
        lead = rows[i][i]
        for j in range(i + 1, n):
            for k in range(i + 1, n):
                rows[j][k] = (rows[j][k] * lead - rows[i][k] * rows[j][i]) // prev
        prev = lead
    return abs(rows[-1][-1])


def matchings(remaining=tuple(range(8))):
    if not remaining:
        yield ()
        return
    a = remaining[0]
    for i, b in enumerate(remaining[1:], 1):
        for suffix in matchings(remaining[1:i] + remaining[i + 1:]):
            yield ((a, b),) + suffix


def canonical(edges):
    """Relabel by discovery order from every starting vertex and color order."""
    neighbors = [{x: y for pair in matching for x, y in (pair, pair[::-1])}
                 for matching in edges]
    variants = []
    for order in permutations(neighbors):
        for root in range(8):
            todo = [root]
            for x in todo:
                for color in order:
                    if color[x] not in todo:
                        todo.append(color[x])
            assert len(todo) == 8
            variants.append(tuple(tuple(todo.index(color[x]) for x in todo) for color in order))
    return min(variants)


def word_classes():
    """Enumerate three disjoint perfect matchings with no triangle."""
    all_pairs = list(matchings())
    first = all_pairs[0]
    classes = set()
    for second in all_pairs[1:]:
        if not set(first).isdisjoint(second):
            continue
        for third in all_pairs[1:]:
            if not (set(first) | set(second)).isdisjoint(third):
                continue
            edges = (first, second, third)
            neighbors = [set() for _ in range(8)]
            for pairs in edges:
                for x, y in pairs:
                    neighbors[x].add(y)
                    neighbors[y].add(x)
            if any(neighbors[x] & neighbors[y] for x in range(8) for y in neighbors[x]):
                continue
            classes.add(canonical(edges))
    for label in sorted(classes):
        columns = []
        for color in label:
            pairs = sorted(set(tuple(sorted((i, j))) for i, j in enumerate(color)))
            columns.append([next(q for q, p in enumerate(pairs) if i in p) for i in range(8)])
        yield tuple(zip(*columns))


def presentations(words):
    for maps in product(permutations(range(4)), repeat=3):
        yield tuple(tuple(p[v] for p, v in zip(maps, word)) for word in words)
