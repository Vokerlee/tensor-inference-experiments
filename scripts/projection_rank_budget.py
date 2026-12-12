"""Classical reconstruction and rank-budget controls in exact research arithmetic.

No routine here is a target-chip implementation or a certified eigensolver.
Exact arithmetic on supplied eigenvalue values does not certify their origin.
"""

from fractions import Fraction as F


def affine_fit(source, codes):
    """Fit a decoder to fixed codes; this minimizes SOURCE, not receiver error."""
    if not source or len(source) != len(codes):
        raise ValueError('Matching nonempty source and code vectors required')
    x, q = list(map(F, source)), list(map(F, codes))
    n = len(x)
    xb, qb = sum(x, F()) / n, sum(q, F()) / n
    variance = sum(((v - qb)**2 for v in q), F())
    cross = sum(((v - xb) * (c - qb) for v, c in zip(x, q, strict=True)), F())
    scale = cross / variance if variance else F()
    offset = xb - scale * qb
    residual = [v - scale * c - offset for v, c in zip(x, q, strict=True)]
    return scale, offset, residual


def spectral_rank_budget(eigenvalues):
    """Best rank-r Frobenius remainder versus the SAME prepared spectral bound.

    Fan's maximum principle gives this optimistic floor for every projector,
    including data-dependent ones. The saved numerical spectra remain inputs,
    not true-operator enclosures. Structural zero eigenvalues may be omitted.
    """
    values = sorted(map(F, eigenvalues), reverse=True)
    if not values or any(v < 0 for v in values):
        raise ValueError('A nonempty nonnegative spectrum required')
    largest, total = values[0], sum(values, F())
    if not largest:
        return dict(trace='0', lambda_max='0', stable_rank=None,
                    rank2_tail='0', rank2_tail_to_spectral=None,
                    rank2_strict_improvement_possible=False,
                    minimum_rank_for_strict_trace_improvement=None)
    tail2 = sum(values[2:], F())
    remaining = total
    minimum = None
    for rank in range(len(values) + 1):
        if remaining < largest:
            minimum = rank
            break
        if rank < len(values):
            remaining -= values[rank]
    return dict(trace=str(total), lambda_max=str(largest),
                stable_rank=str(total / largest), rank2_tail=str(tail2),
                rank2_tail_to_spectral=str(tail2 / largest),
                rank2_strict_improvement_possible=tail2 < largest,
                minimum_rank_for_strict_trace_improvement=minimum)
