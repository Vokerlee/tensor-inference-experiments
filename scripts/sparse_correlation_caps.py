"""Exact ceilings for selected-coefficient, Gershgorin-completed observers.

For source residual r, U0 = sum_i (Gii + sum_j!=i |Gij|) r_i^2.
Keeping at most d observed edges per vertex can decrease this squared bound
by at most R_d U0. This is not a bound on admission counts or energy savings.
It does not cover reweighted sparse majorants or arbitrary nonlinear observers.
"""

from fractions import Fraction


def relative_caps(diagonal, offdiagonal_sums, prefixes):
    """Return every exact row ratio and the uniform degree-budget ceiling.

    prefixes[i][d] is the sum of the d largest off-diagonal magnitudes in row i.
    Zero diagonal-bound rows must be wholly zero. Input validation checks the
    table contract; provenance of the underlying form is the caller's duty.
    """
    n = len(diagonal)
    if not 1 <= n <= 256 or len(offdiagonal_sums) != n or len(prefixes) != n:
        raise ValueError("Consistent bounded row tables are required")
    scalars = list(diagonal) + list(offdiagonal_sums)
    if any(type(x) is not int for x in scalars):
        raise ValueError("Integer coefficients are required")
    denominators = []
    rows = []
    for diagonal_i, total, prefix in zip(diagonal, offdiagonal_sums, prefixes, strict=True):
        if (len(prefix) != n or any(type(x) is not int for x in prefix)
                or prefix[0] != 0 or prefix[-1] != total or total < 0):
            raise ValueError("Complete nonnegative top-edge prefix tables are required")
        increments = [right - left for left, right in zip(prefix, prefix[1:])]
        if any(x < 0 for x in increments) or increments != sorted(increments, reverse=True):
            raise ValueError("Prefixes must describe sorted nonnegative magnitudes")
        denominator = diagonal_i + total
        if denominator < 0 or (denominator == 0 and total != 0):
            raise ValueError("A nonnegative baseline with wholly zero null rows is required")
        denominators.append(str(denominator))
        rows.append([Fraction(2 * value, denominator) if denominator else Fraction(0)
                     for value in prefix])
    raw = [max(row[d] for row in rows) for d in range(n)]
    caps = [min(Fraction(1), value) for value in raw]
    return dict(dimension=n, baseline_diagonal=denominators,
                row_ratios=[[str(x) for x in row] for row in rows],
                raw_caps=list(map(str, raw)), squared_improvement_caps=list(map(str, caps)),
                remaining_factors=[str(1 - value) for value in caps])
