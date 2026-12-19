"""Test which offset differences suffice by exhaustively decoding retained observations."""

from collections import Counter, defaultdict
from itertools import combinations, product
import json


def partitions(size):
    if size == 1:
        yield (0,)
        return
    for labels in partitions(size - 1):
        for label in range(max(labels) + 2):
            yield labels + (label,)


def observations(p, keys, groups):
    """Enumerate possible selected branches for every retained prefix, k = 1."""
    buckets = defaultdict(set)
    for d in product((0, 1), repeat=p):
        for m in keys:
            offsets = tuple(x - m[groups.index(g)] for x, g in zip(m, groups))
            branch = max(range(p), key=lambda i: (d[i], m[i], -i))
            buckets[d, offsets].add(branch)
    return {(d, tuple(sorted(winners))) for (d, _), winners in buckets.items()}


def possible(total, t, band):
    # Compare f(total) with f(t) and f(t + band) by cross multiplication.
    a = total**2
    b = (t + band)**2
    if 2 * a <= t**2 + a:
        return 1
    if a * (t**2 + b) > b * (t**2 + a):
        return 2
    return 3


def feasible(buckets, tail, band, t):
    for d, winners in buckets:
        if len(winners) < 2:
            continue
        for q in range(t + 1):
            answers = 3
            for i in winners:
                answers &= possible(d[i] + tail[i] + q, t, band)
            if not answers:
                return False
    return True


def test(p):
    groups = list(partitions(p))
    keys = list(product((-1, 0, 1), repeat=p))
    fibers = {g: observations(p, keys, g) for g in groups}
    checks = Counter()
    for tail in product(range(3), repeat=p):
        for band in range(3):
            edges = [(i, j) for i, j in combinations(range(p), 2)
                     if abs(tail[i] - tail[j]) > band]
            for g, buckets in fibers.items():
                predicted = all(g[i] == g[j] for i, j in edges)
                actual = feasible(buckets, tail, band, 3)
                assert predicted == actual, (p, tail, band, g)
                checks['safe' if actual else 'unsafe'] += 1
    # Restrict the input support by tying all common offsets.
    locked = [(x,) * p for x in (-1, 0, 1)]
    singletons = tuple(range(p))
    fixed = observations(p, locked, singletons)
    assert feasible(fixed, (0,) * (p - 1) + (2,), 0, 3)
    assert not feasible(fibers[singletons], (0,) * (p - 1) + (2,), 0, 3)
    return dict(checks, partitions=len(groups), prefixes=6**p)


if __name__ == "__main__":
    print(json.dumps({p: test(p) for p in (2, 3, 4)}, sort_keys=True))
