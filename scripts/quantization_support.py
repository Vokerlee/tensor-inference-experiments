"""Classical budgeted-support envelopes for quantization moment summaries.

For nonnegative coefficients d and variances v, a prepared affine pair (t, a)
with a=sum(max(d-t, 0)) bounds dot(d, v) by t*sum(v)+a*max(v).
These are real/rational research tools, not outward-rounded hardware kernels.
See Bertsimas and Sim, The Price of Robustness (2004), Section 3.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SupportPiece:
    rank: int
    threshold: object
    excess: object


def prepare_support(coefficients, ranks=None):
    """Prepare selected dual-feasible thresholds, including the max bound.

    All ranks give the exact continuous box/simplex support, rather than the
    worst error over a finite stochastic-rounding variance alphabet.
    """
    ordered = sorted(coefficients, reverse=True)
    if not ordered or any(value < 0 for value in ordered):
        raise ValueError('Nonempty nonnegative coefficients are required')
    size = len(ordered)
    if ranks is None:
        selected = range(size + 1)
    else:
        selected = sorted({0, size, *(rank for rank in ranks if 0 <= rank <= size)})
    return tuple(
        SupportPiece(rank, ordered[rank] if rank < size else 0,
                     sum(max(value - ordered[rank], 0) for value in ordered)
                     if rank < size else sum(ordered))
        for rank in selected
    )


def support_upper(table, total, maximum):
    """Evaluate a prepared envelope on scalar sum/max observations."""
    if total < 0 or maximum < 0 or (maximum == 0 and total != 0):
        raise ValueError('Inconsistent nonnegative moment summaries')
    return min(piece.threshold * total + piece.excess * maximum for piece in table)


def fractional_support(coefficients, total, maximum):
    """Sorted fractional-fill control, requiring all coefficient information."""
    ordered = sorted(coefficients, reverse=True)
    if total < 0 or maximum < 0 or total > len(ordered) * maximum:
        raise ValueError('Infeasible box/simplex summaries')
    if maximum == 0:
        return total
    count = int(total // maximum)
    result = maximum * sum(ordered[:count])
    if count < len(ordered):
        result += (total - count * maximum) * ordered[count]
    return result
