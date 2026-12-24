"""Bound the codebook for accumulator layouts with no extra writes."""
import argparse
import json
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations
from math import ceil
from pathlib import Path
from random import Random

from check_masked_fanout import images, layouts, support
from inverse_fanout import (
    CORNERS, determinant, inverse_columns, inverse_scaled, matvec, tensor_rows,
)

ALL = tuple(range(8))
DEMANDS = tuple(s for k in range(5, 9) for s in combinations(ALL, k))
SHAPES = tuple(sorted(set(min(images(s)) for s in DEMANDS)))
ROWS = inverse_columns()
COL = tuple(support(v) for v in ROWS)


def relabel(words, axes, flip):
    # Exchanging spatial endpoints swaps 0 and 1 and preserves 2 and
    # 3 up to a row sign. The result remains an integer circuit.
    def letter(code, i):
        return code ^ (flip >> i & 1) if code < 2 else code

    return tuple(tuple(letter(w[j], i) for i, j in enumerate(axes)) for w in words)


def menu():
    masks = {s: sum(1 << i for i in s) for s in DEMANDS}
    found = {frozenset([ALL]): tuple(tuple(map(int, s)) for s in
                                   ('000', '022', '103', '230', '121', '212', '333', '311'))}
    for sites in SHAPES:
        if sites == ALL:
            continue
        candidates, eligible = layouts(sites, 4)
        other = tuple(CORNERS[i] for i in ALL if i not in sites)
        for indices in eligible:
            small = [candidates[i][1] for i in indices]
            if not determinant(small):
                continue
            words = tuple(candidates[i][0] for i in indices) + other
            footprint = 0
            for i in indices:
                w = candidates[i][0]
                if max(w) >= 2:
                    footprint |= support(tensor_rows([w])[0])
            # Singletons inside the footprint are active too.
            active = [candidates[i][2] for i in indices
                      if support(tensor_rows([candidates[i][0]])[0]) & footprint]
            loads = tuple(sum(hit >> t & 1 for hit in active) for t in range(64))
            possible = frozenset(s for s, m in masks.items()
                                 if m & footprint == footprint and
                                 all(q + (v & m & ~footprint).bit_count() <= 4
                                     for q, v in zip(loads, COL)))
            assert sites in possible
            if possible not in found:
                found[possible] = words
            elif determinant(tensor_rows(found[possible])) > determinant(small):
                found[possible] = words
    expanded = {}
    for family, words in found.items():
        for axes in permutations(range(3)):
            for flip in range(8):
                idx = [CORNERS.index(tuple(CORNERS[i][j] ^ (flip >> a & 1)
                                           for a, j in enumerate(axes))) for i in ALL]
                group = frozenset(tuple(sorted(idx[i] for i in s)) for s in family)
                expanded.setdefault(group, relabel(words, axes, flip))
    maximal = {}
    for group in sorted(expanded, key=lambda g: (-len(g), sorted(g))):
        if not any(group <= other for other in maximal):
            maximal[group] = expanded[group]
    return maximal


def dual(rows, sizes):
    """Solve the small symmetry-reduced packing LP over the rationals."""
    table = []
    n = len(rows)
    for i, row in enumerate(rows):
        table.append(list(row) + [int(i == j) for j in range(n)] + [1])
    table.append([-x for x in sizes] + [0] * (n + 1))
    table = [list(map(Fraction, r)) for r in table]
    basic = list(range(len(sizes), len(sizes) + n))
    while min(table[-1][:-1]) < 0:
        j = next(j for j, x in enumerate(table[-1][:-1]) if x < 0)
        _, _, i = min((r[-1] / r[j], basic[k], k) for k, r in enumerate(table[:-1])
                      if r[j] > 0)
        basic[i] = j
        table[i] = [x / table[i][j] for x in table[i]]
        for k, r in enumerate(table):
            if k != i and r[j]:
                table[k] = [x - r[j] * y for x, y in zip(r, table[i])]
    weights = [table[basic.index(i)][-1] if i in basic else Fraction(0)
               for i in range(len(sizes))]
    assert min(weights) >= 0
    assert max(sum(a * b for a, b in zip(row, weights)) for row in rows) <= 1
    return weights


def cover(groups, prices):
    """Greedy upper certificate with reproducible tie variation."""
    rng = Random(829)
    best = None
    for _ in range(256):
        need = set(DEMANDS)
        chosen = []
        order = list(groups)
        rng.shuffle(order)
        score = {s: float(prices[s]) + rng.random() * 0.6 for s in DEMANDS}
        while need:
            pick = max(order, key=lambda g: sum(score[s] for s in g if s in need))
            assert pick & need
            need -= pick
            chosen.append(pick)
        for g in chosen.copy():
            if g <= set().union(*(h for h in chosen if g != h)):
                chosen.remove(g)
        if best is None or len(chosen) < len(best):
            best = chosen
    return best


def certify(words, family):
    matrix = tensor_rows(words)
    scale, decoder = inverse_scaled(matrix)
    for sites in family:
        groups = [sites] + [(i,) for i in ALL if i not in sites]
        work = 0
        for g in groups:
            for v in ROWS:
                piece = [x if i in g else 0 for i, x in enumerate(v)]
                updates = matvec(matrix, piece)
                hits = sum(x != 0 for x in updates)
                work += hits
                assert hits <= 4 and matvec(decoder, updates) == [scale*x for x in piece]
        assert work == 216
    return dict(words=[''.join(map(str, w)) for w in words], scale=scale,
                served=[''.join(map(str, s)) for s in sorted(family)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    groups = menu()
    shapes = {s: SHAPES.index(min(images(s))) for s in DEMANDS}
    sizes = [list(shapes.values()).count(i) for i in range(len(SHAPES))]
    profiles = Counter(tuple(sum(shapes[s] == i for s in g) for i in range(len(SHAPES)))
                       for g in groups)
    weights = dual(sorted(profiles), sizes)
    prices = {s: weights[i] for s, i in shapes.items()}
    lower = ceil(sum(prices.values()))
    chosen = cover(groups, prices)
    assert set().union(*chosen) == set(DEMANDS)
    result = dict(majority_lower=lower, majority_upper=len(chosen),
                  maximal_families=len(groups), shapes=SHAPES, counts=sizes,
                  weights=list(map(str, weights)), profiles=sorted(profiles),
                  witnesses=[certify(groups[g], g) for g in chosen])
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
