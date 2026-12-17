"""Prepare weight-only paired residual metrics with an output Gram bound."""

from dataclasses import dataclass
from math import inf, nextafter, sqrt

import numpy as np

from receiver_spectral_information import ceil_root, infinity_norm, square


GRID = 1 << 13
DENOMINATOR = 420


@dataclass(frozen=True)
class PreparedMetric:
    pairs: tuple
    spectral_upper: float

    def residual_energy(self, error):
        numerator = 4*sum(value**2 for value in error)
        numerator += sum(2*c*error[i]*error[j] for i, j, c in self.pairs)
        return numerator/4


def locate_pairs(weights, spans, window):
    """Match within windows, using only the two column lengths and inner product."""
    result = []
    for lo, hi in spans:
        for start in range(lo, hi, window):
            stop = min(start+window, hi)
            block = weights[:, start:stop]
            gram = block.T @ block
            edges = []
            for i in range(stop-start):
                for j in range(i+1, stop-start):
                    maximum = max(gram[i, i], gram[j, j])
                    signed = round(4*float(gram[i, j])/maximum) if maximum else 0
                    signed = int(min(3, max(-3, signed)))
                    if signed:
                        edges.append((-abs(float(gram[i, j])), i, j, signed))
            used = set()
            for _, i, j, signed in sorted(edges):
                if i not in used and j not in used:
                    result.append((i+start, j+start, signed))
                    used.update((i, j))
    return tuple(result)


def prepare(weights, pairs):
    """Bound W M^-1 W^T using an exactly summed integer Gram and envelope.

    Input weights use a common power-of-two normalization external to this
    function. Their magnitudes are at most one. A dyadic offline copy and a
    uniform entry roundoff bound enclose its distance to these weights.
    """
    assert np.abs(weights).max() <= 1
    decoded = np.rint(weights*GRID)
    rotated = decoded.copy()
    factors = np.full(weights.shape[1], DENOMINATOR, dtype=np.float64)
    for i, j, signed in pairs:
        rotated[:, i] = decoded[:, i]+decoded[:, j]
        rotated[:, j] = decoded[:, i]-decoded[:, j]
        assert 2*DENOMINATOR % (4+signed) == 2*DENOMINATOR % (4-signed) == 0
        factors[i] = 2*DENOMINATOR//(4+signed)
        factors[j] = 2*DENOMINATOR//(4-signed)
    # Every product and partial sum is an exactly representable integer,
    # regardless of BLAS reassociation, under this absolute-sum limit.
    magnitude = int(np.abs(rotated).max())
    assert magnitude**2 * sum(map(int, factors)) < 1 << 53
    gram = ((rotated*factors) @ rotated.T).astype(np.int64)
    assert np.array_equal(gram, gram.T)
    integer = gram.tolist()
    squared = square(integer)
    fourth = square(squared)
    cap = min(infinity_norm(integer), ceil_root(infinity_norm(squared), 2),
              ceil_root(infinity_norm(fourth), 4))
    cap = nextafter(cap/(DENOMINATOR*GRID**2), inf)
    # A spectral bound for (W-W_prepared) M^-1/2 by its entrywise envelope.
    coefficient = max((abs(c) for _, _, c in pairs), default=0)/4
    remainder = nextafter(sqrt(weights.size/(1-coefficient))/(2*GRID), inf)
    spectral_upper = nextafter((sqrt(cap)+remainder)**2 * (1+1e-14), inf)
    return PreparedMetric(pairs, spectral_upper)
