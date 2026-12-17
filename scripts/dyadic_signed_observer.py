"""Exact integer bounds for a compiled signed block-sum receiver observer."""

from math import isqrt, lcm

import numpy as np


MAX_INT64 = (1 << 63) - 1


def integer_matrix(source):
    if not np.all(np.isfinite(source)) or np.max(np.abs(source)) > 1 << 53:
        return None
    codes = source.astype(np.int64)
    if not np.array_equal(codes, source):
        return None
    packed = 0
    for value in codes.flat:
        packed |= abs(int(value))
    exponent = (packed & -packed).bit_length() - 1 if packed else 0
    aligned = codes >> exponent
    cap = int(np.max(np.abs(aligned)))
    # Bound every partial sum, not just the final dot product.
    if cap**2 * aligned.shape[1] > MAX_INT64:
        return None
    return aligned, exponent


def ceil_sqrt(value):
    root = isqrt(value)
    return root + (root * root < value)


def square_norm(row):
    return sum(int(x)**2 for x in row)


def exact_outputs(matrix, rows):
    bound = int(np.max(np.abs(matrix))) * max(sum(abs(int(x)) for x in row) for row in rows)
    if bound <= MAX_INT64 and max(abs(int(x)) for row in rows for x in row) <= MAX_INT64:
        return (np.asarray(rows, dtype=np.int64) @ matrix.T).astype(object)
    return np.asarray([[sum(int(v) * int(x) for v, x in zip(row, operand, strict=True))
                        for row in matrix] for operand in rows], dtype=object)


def plan(matrix, rank, signs):
    width = matrix.shape[1]
    starts = np.linspace(0, width, rank + 1, dtype=int)
    lengths = np.diff(starts).tolist()
    denominator = lcm(*lengths)
    projections = np.add.reduceat(matrix * signs, starts[:-1], axis=1).astype(object)
    factors = np.asarray([denominator // size for size in lengths], dtype=object)
    covariance = (matrix @ matrix.T).astype(object) * denominator
    complement = covariance - (projections * factors) @ projections.T
    assert min(complement.diagonal()) >= 0
    ceiling = max(sum(abs(x) for x in row) for row in complement)
    return starts, denominator, factors, projections, ceiling


def constrained_radius_squared(rows, signs, starts, denominator, factors):
    sums = np.add.reduceat(np.asarray(rows, dtype=object) * signs, starts[:-1], axis=1)
    source = np.asarray([square_norm(r) for r in rows], dtype=object) * denominator
    remaining = source - np.sum(sums * sums * factors, axis=1)
    assert min(remaining) >= 0
    return sums, remaining


def observe(weights, raw, compact, bias, rank, signs, divisor, relu=False):
    """Check exact decoded arithmetic; any device roundoff needs a separate bound."""
    compiled = integer_matrix(weights)
    if compiled is None:
        return None
    matrix, exponent = compiled
    shift = 1 << exponent
    starts, denominator, factors, projections, ceiling = plan(matrix, rank, signs)
    original = np.asarray(raw, dtype=object)
    compressed = np.asarray(compact, dtype=object)
    delta = compressed - original
    offset = np.asarray(bias, dtype=object)
    observed = exact_outputs(matrix, compressed) * shift + offset
    reference = exact_outputs(matrix, original) * shift + offset
    preactivation_error = [square_norm(row) for row in observed - reference]

    error_sums, residual = constrained_radius_squared(delta, signs, starts, denominator, factors)
    known = (error_sums * factors) @ projections.T
    radius = [(ceil_sqrt(square_norm(center)) + ceil_sqrt(ceiling * tail)) * shift
              for center, tail in zip(known, residual, strict=True)]
    assert all(actual * denominator**2 <= bound**2
               for actual, bound in zip(preactivation_error, radius, strict=True))
    if relu:
        observed = np.maximum(observed, 0)
        reference = np.maximum(reference, 0)
    true = [square_norm(row) for row in observed - reference]
    exact_energy = [square_norm(row) for row in reference]
    head = [(divisor + 1)**2 * bound**2 <= denominator**2 * square_norm(row)
            for bound, row in zip(radius, observed, strict=True)]

    early = None
    if not relu:
        input_sums, unknown = constrained_radius_squared(original, signs, starts, denominator, factors)
        signal = (input_sums * factors) @ projections.T * shift + offset * denominator
        floor = [max(0, isqrt(square_norm(center)) - ceil_sqrt(ceiling * tail) * shift)
                 for center, tail in zip(signal, unknown, strict=True)]
        assert all(lo**2 <= denominator**2 * r for lo, r in zip(floor, exact_energy, strict=True))
        early = [divisor * bound <= lo for bound, lo in zip(radius, floor, strict=True)]
    actual = [err * divisor**2 <= ref for err, ref in zip(true, exact_energy, strict=True)]
    assert all(not bound or truth for bound, truth in zip(head, actual, strict=True))
    assert early is None or all(not bound or truth for bound, truth in zip(early, actual, strict=True))
    return dict(observed=sum(head), early=None if early is None else sum(early), actual=sum(actual),
                squared_error=sum(true), absolute_bound_scaled=sum(r**2 for r in radius),
                scale=denominator**2)
