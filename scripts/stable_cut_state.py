"""Compute exact state dimensions for a linear cut with noisy suffix data."""

import argparse
import hashlib
import json
from fractions import Fraction
from itertools import product
from math import cos, pi, sin, sqrt
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/stable-cut-state-20261216/protocol.json"
DIGEST = "fbb94d488ad8a1f9ef26209bc061a0237ef35fb5a8c7d35ca323e555629725f4"
PREFIX_CASES = {
    "zero-suffix": ([[1, 0], [0, 1]], [[0, 0]], [[1, 0], [0, 1]]),
    "missing-weak-lane": ([[1, 0], [0, 1]], [[1, 0]], [[1, 0]]),
    "paid-weak-lane": ([[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                       [[2, 0, 0], [0, 1, 0], [0, 0, Fraction(1, 2)]], [[1, 0, 1]]),
    "boundary-indefinite": ([[1, 1]], [[1, -1]], [[1, 0]]),
    "inaccessible-common-null": ([[0, 0, 1]], [[1, 0, 0]], [[0, 1, 0]]),
}


def load_protocol():
    raw = PROTOCOL.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DIGEST
    return json.loads(raw)


def inertia(matrix):
    rows = [list(map(Fraction, row)) for row in matrix]
    remaining = list(range(len(rows)))
    positive = negative = 0
    while remaining:
        pivot = next((i for i in remaining if rows[i][i]), None)
        if pivot is not None:
            remaining.remove(pivot)
            diag = rows[pivot][pivot]
            positive += diag > 0
            negative += diag < 0
            active = [i for i in remaining if rows[i][pivot]]
            for i in active:
                for j in active:
                    rows[i][j] -= rows[i][pivot] * rows[j][pivot] / diag
            continue
        pair = next(((i, j) for i in remaining for j in remaining if i < j and rows[i][j]), None)
        if pair is None:
            break
        p, q = pair
        remaining.remove(p)
        remaining.remove(q)
        positive += 1
        negative += 1
        for i in remaining:
            for j in remaining:
                rows[i][j] -= (rows[i][p] * rows[j][q] + rows[i][q] * rows[j][p]) / rows[p][q]
    return [positive, negative, len(remaining)]


def null_basis(p, n):
    rows = [list(map(Fraction, row)) for row in p]
    pivots = []
    for col in range(n):
        i = len(pivots)
        k = next((j for j in range(i, len(rows)) if rows[j][col]), None)
        if k is None:
            continue
        rows[i], rows[k] = rows[k], rows[i]
        rows[i] = [value / rows[i][col] for value in rows[i]]
        for j in range(len(rows)):
            if j != i:
                rows[j] = [a-rows[j][col]*b for a, b in zip(rows[j], rows[i], strict=True)]
        pivots.append(col)
    basis = []
    for col in range(n):
        if col not in pivots:
            vec = [Fraction(int(i == col)) for i in range(n)]
            for row, pivot in zip(rows, pivots):
                vec[pivot] = -row[col]
            basis.append(vec)
    return basis


def prefix_case(name):
    y, f, p = PREFIX_CASES[name]
    n = len(y[0])
    h = [[sum(row[i]*row[j] for row in y) - sum(row[i]*row[j] for row in f)
          for j in range(n)] for i in range(n)]
    kernel = null_basis(p, n)
    restricted = [[sum(a[i]*h[i][j]*b[j] for i, j in product(range(n), repeat=2))
                   for b in kernel] for a in kernel]
    dimensions = inertia(h)
    hidden = inertia(restricted)
    return {"name": name, "inertia": dimensions, "hidden": hidden,
            "minimum": dimensions[0] if hidden[0] == 0 else None}


def cyclic_case(n, gain, receiver):
    gain2 = Fraction(gain)**2
    coefficient = -gain2 if receiver == "identity" else 1 - gain2
    diagonal = int(receiver == "identity")
    h = [[(diagonal + 2*coefficient) if i == j else -coefficient if (i-j)%n in (1, n-1) else 0
          for j in range(n)] for i in range(n)]
    return {"size": n, "gain": gain, "receiver": receiver, "inertia": inertia(h)}


def block_decode(sums, differences, size):
    values = []
    for total, relative in zip(sums, differences, strict=True):
        offsets = [0]
        for edge in relative:
            offsets.append(offsets[-1] + edge)
        first = Fraction(total - sum(offsets), size)
        values.extend(first + value for value in offsets)
    return values


def block_cases(n, size):
    basis = [[int(i == p) for i in range(n)] for p in range(n)]
    sources = [*basis, [(-1)**i for i in range(n)], [(i % 7) - 3 for i in range(n)]]
    tests = []
    for x in sources:
        sums = [sum(x[start:start+size]) for start in range(0,n,size)]
        edges = [[x[j+1]-x[j] for j in range(start,start+size-1)] for start in range(0,n,size)]
        decoded = block_decode(sums, edges, size)
        assert decoded == x
        tests.append({"sums":sums, "edges":edges, "decoded":list(map(int,decoded))})
    gain = 1/(2*sin(pi/(2*size)))
    count = n//size
    witness = None
    if count % 2 == 0:
        mode = [(-1)**(i//size) * cos(pi*((i%size)+0.5)/size) for i in range(n)]
        numerator = sum(x*x for x in mode)
        denominator = sum((mode[(i+1)%n]-x)**2 for i, x in enumerate(mode))
        witness = sqrt(numerator/denominator)
    return {"size":n, "block":size, "rank":count, "optimal_at_gain":2*((count-1)//2)+1,
            "gain":gain, "even_witness":witness, "reconstructions":tests}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = load_protocol()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = {
        "cyclic": [cyclic_case(*args) for args in product(spec["sizes"], spec["gains"], spec["outputs"])],
        "prefix": [prefix_case(name) for name in spec["prefix_cases"]],
        "blocks": [block_cases(n, b) for n, b in product(spec["sizes"], spec["blocks"]) if n % b == 0],
    }
    for name, records in cases.items():
        (args.output / f"{name}.json").write_text(json.dumps(records, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
