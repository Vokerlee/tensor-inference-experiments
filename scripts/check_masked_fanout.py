"""Generate and independently validate minimal-work masked return circuits."""
import argparse
import json
from itertools import combinations, permutations
from pathlib import Path

from inverse_fanout import (
    CODES, CORNERS, determinant, inverse_columns, inverse_scaled, matvec, tensor_rows,
)


def images(sites):
    """Cube isometries permute the column family up to signs."""
    for order in permutations(range(3)):
        for mask in range(8):
            yield tuple(sorted(sum(CORNERS[i][j] << bit for bit, j in enumerate(order)) ^ mask
                               for i in sites))


def support(row):
    return sum(1 << i for i, x in enumerate(row) if x)


def layouts(sites, cap):
    cols = inverse_columns()
    candidates = []
    for word, row in zip(CODES, tensor_rows(CODES), strict=True):
        if any(x and i not in sites for i, x in enumerate(row)):
            continue
        hits = support(matvec(cols, row))
        assert hits.bit_count() == 27
        candidates.append((word, [row[i] for i in sites], hits))

    def search(depth, start, levels):
        if depth == len(sites):
            yield ()
            return
        for i in range(start, len(candidates) - len(sites) + depth + 1):
            hits = candidates[i][2]
            if hits & levels[-1]:
                continue
            next_levels = (levels[0] | hits,) + tuple(
                curb | (hits & prev) for curb, prev in zip(levels[1:], levels))
            for suffix in search(depth + 1, i + 1, next_levels):
                yield (i,) + suffix

    return candidates, search(0, 0, (0,) * cap)


def solve(sites, cap):
    candidates, eligible = layouts(sites, cap)
    seen = 0
    feasible = 0
    best = None
    for indices in eligible:
        seen += 1
        matrix = [candidates[i][1] for i in indices]
        det = determinant(matrix)
        if not det:
            continue
        feasible += 1
        if best and det > best[0]:
            continue
        divisor, decoder = inverse_scaled(matrix)
        score = (det, divisor, sum(abs(x) for r in decoder for x in r), indices)
        if best is None or score < best:
            best = score
    result = dict(sites=sites, cap=cap, candidates=len(candidates),
                  within_cap=seen, bases=feasible)
    if best:
        det, scale, cost, indices = best
        words = [candidates[i][0] for i in indices]
        matrix = [[row[i] for i in sites] for row in tensor_rows(words)]
        divisor, decoder = inverse_scaled(matrix)
        assert divisor == scale
        for col in inverse_columns():
            part = [col[i] for i in sites]
            updates = matvec(matrix, part)
            assert sum(x != 0 for x in updates) <= cap
            assert matvec(decoder, updates) == [divisor * x for x in part]
        result.update(words=[''.join(map(str, w)) for w in words], determinant=det,
                      scale=scale, decoder_l1=cost, decoder=decoder)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = []
    for size in (5, 6, 7):
        for sites in combinations(range(8), size):
            if sites != min(images(sites)):
                continue
            result = solve(sites, 4)
            cases.append(result)
            if not result['bases']:
                cases.append(solve(sites, 5))
    assert sum(len(set(images(c['sites']))) for c in cases if c['cap'] == 4) == 92
    args.output.write_text(json.dumps(cases, indent=2) + "\n")


if __name__ == "__main__":
    main()
