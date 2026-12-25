"""Separate early BF16 prefixes with late A4 scale probes on a fixed W8 reader."""

import argparse
from fractions import Fraction as F
import json
from math import fsum
from pathlib import Path

from archived_grn_fc2_credit import load, operands


EARLY, LATE = 128, 128
LEVEL, STEP = 7, F(1, 128)
MAX_PREFIX = F(1, 16)
DIGITS = (1, 2, 4, 6, 8)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def cross_terms(matrix, dimension):
    """Integer Gram entries. A common binary exponent cancels in every bound."""
    columns = list(zip(*matrix, strict=True))
    suffix = columns[EARLY:EARLY + LATE]
    prefix = columns[:dimension]
    cross = [[dot(b, a) for a in prefix] for b in suffix]
    late = [[dot(b, a) for a in suffix] for b in suffix]
    return cross, late


def propose(cross, divisor):
    """Float elimination proposes a left inverse. No decision uses its accuracy."""
    rows = [[x / divisor for x in row] for row in cross]
    columns = list(zip(*rows, strict=True))
    count = len(columns)
    augmented = [[fsum(a * b for a, b in zip(x, y, strict=True))
                  for y in columns] + list(x) for x in columns]
    for k in range(count):
        pivot = max(range(k, count), key=lambda r: abs(augmented[r][k]))
        augmented[pivot], augmented[k] = augmented[k], augmented[pivot]
        scale = augmented[k][k]
        if not scale:
            raise ArithmeticError("singular floating proposal")
        row = [x / scale for x in augmented[k]]
        for j in range(count):
            if j != k:
                z = augmented[j][k]
                augmented[j] = [x - z * y for x, y in zip(augmented[j], row, strict=True)]
        augmented[k] = row
    unit = 1 << 48
    return [[round(x * unit) for x in row[count:]] for row in augmented], divisor * unit


def lower_bound(cross, diagonal, inverse, target):
    """Certify max_i |(cross x)_i| / diagonal_i >= slope * max_j |x_j|."""
    columns = list(zip(*cross, strict=True))
    defect, weight = 0, 0
    assert len(inverse) == len(columns)
    for i, row in enumerate(inverse):
        defect = max(defect, sum(abs(dot(row, col) - (target if i == j else 0))
                                 for j, col in enumerate(columns)))
        weight = max(weight, dot(list(map(abs, row)), diagonal))
    if defect >= target or not weight:
        raise ArithmeticError("unverified inverse")
    return F(target - defect, weight), F(defect, target)


def cover(radius, coefficient):
    """One bounded BF16 component approximates the current signed remainder."""
    def bound(bits):
        gap = F(abs(coefficient), 1 << bits)
        return max(radius - 127 * gap, gap / 2)

    # Every signed integer in [-127, 127] times any of these steps is BF16.
    exponent = min(range(8, 41), key=bound)
    return bound(exponent), exponent


def threshold_plan(cross, gram, accuracy):
    """Cover every required midpoint, not just the one used by a witness."""
    plans, errors = [], []
    for i, (row, late) in enumerate(zip(cross, gram, strict=True)):
        diag = late[i]
        radius = STEP * LEVEL / 2 * diag + MAX_PREFIX * sum(map(abs, row))
        choices = sorted((j for j in range(LATE) if j != i), key=lambda j: -abs(late[j]))
        plan = []
        for j in choices:
            if radius <= accuracy * diag:
                break
            radius, exponent = cover(radius, late[j])
            plan.append((j, exponent))
        plans.append(plan)
        errors.append(radius / diag)
    return plans, max(errors)


def is_bf16(x):
    """All nonzero witness values are normal BF16 dyadics."""
    if not x:
        return True
    assert x.denominator.bit_count() == 1
    n = abs(x.numerator)
    significand = n // (n & -n)
    return significand.bit_length() <= 8 and -126 <= n.bit_length() - x.denominator.bit_length() <= 127


def direct_loss(matrix, prefix, suffix, peak):
    """Evaluate the two actual matrix losses with no Gram simplification."""
    x = prefix + suffix
    assert all(map(is_bf16, x))
    assert len(x) == EARLY + LATE
    losses = []
    for scale in (F(1), 1 + STEP):
        codes = [round(v / scale) for v in x]
        assert codes[EARLY + peak] == LEVEL and sum(map(abs, codes)) == LEVEL
        err = [v - scale * c for v, c in zip(x, codes, strict=True)]
        losses.append(sum(dot(row[:len(x)], err) ** 2 for row in matrix))
    return losses[1] - losses[0]


def witness(matrix, cross, gram, plans, dimension, gap):
    """Two legal prefixes differing in just one last-place increment."""
    a = [F(-1, 16)] * dimension
    b = a.copy()
    b[-1] += F(1, 2048)
    i = max(range(LATE), key=lambda j: F(abs(cross[j][-1]), gram[j][j]))
    diag = gram[i][i]
    residual = STEP * LEVEL * diag / 2 - dot(cross[i], [x + y for x, y in zip(a, b)]) / 2
    tail = [F(0)] * LATE
    tail[i] = F(LEVEL)
    for j, bits in plans[i]:
        coeff = gram[i][j]
        if coeff:
            step = F(1, 1 << bits)
            digit = max(-127, min(127, round(residual / (coeff * step))))
            tail[j] = step * digit
            residual -= coeff * tail[j]
    scale = diag * (STEP * LEVEL) ** 2
    pad = [F(0)] * (EARLY - dimension)
    losses = [direct_loss(matrix, x + pad, tail, i) / scale for x in (a, b)]
    assert losses[0] * losses[1] < 0 and min(map(abs, losses)) >= gap
    return dict(peak=i, suffix_nonzero={j: str(v) for j, v in enumerate(tail) if v},
                signed_loss_gaps=list(map(float, losses)))


def certificate(matrix, dimension):
    cross, gram = cross_terms(matrix, dimension)
    diagonal = [row[i] for i, row in enumerate(gram)]
    assert min(diagonal) > 0
    inverse, target = propose(cross, max(diagonal))
    slope, defect = lower_bound(cross, diagonal, inverse, target)
    plans, error = threshold_plan(cross, gram, slope / (2048 * 8))
    limits = []
    for digits in DIGITS:
        spacing = F(1, 1 << (digits + 3))
        gap = (slope * spacing - 2 * error) / (STEP * LEVEL)
        limits.append(dict(digits=digits, bits=digits * dimension,
                           gap_exact=str(gap), gap=float(gap)))
    example = witness(matrix, cross, gram, plans, dimension, gap) if gap > 0 else None
    return dict(dimension=dimension, slope=str(slope), slope_display=float(slope),
                relative_defect=float(defect), max_threshold_error=float(error),
                max_adjustment_coordinates=max(map(len, plans)), limits=limits,
                witness=example)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = []
    for block in (0, 1, 2):
        data = load(block, [0])
        matrix, _, _ = operands(data)
        probes = [certificate(matrix, dim) for dim in (96, 64, 32)]
        output.append(dict(block=block, certificates=probes, hashes=data[-1]))
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
