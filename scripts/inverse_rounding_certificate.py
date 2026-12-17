"""Bound the incremental inverse rounding error from vector peak information."""

from functools import lru_cache
from math import fsum, hypot, sqrt

from causal_inverse_precision import FP32, actual_radius
from inverse_state_precision_plan import HORIZONTAL
from inverse_state_schedule import identity


UNIT = 2.0**-24
MIN_ROUND = 2.0**-150
EPSILON = 1e-8


@lru_cache(maxsize=None)
def transfers(nodes, sinks, readout, leaves=16):
    rows = []
    for coefficients in readout:
        weight = [0] * (leaves + len(nodes))
        for node, coefficient in zip(sinks, coefficients, strict=True):
            weight[node] = coefficient
        for node in range(len(weight) - 1, leaves - 1, -1):
            for reference in nodes[node - leaves]:
                weight[identity(reference)] += weight[node] if reference >= 0 else -weight[node]
        rows.append(tuple(weight))
    return tuple(rows)


class RoundingEnvelope:
    """Track scalar error and magnitude bounds for a single output panel."""

    def __init__(self, nodes, sinks):
        identity_rows = tuple(tuple(int(i == j) for i in range(len(sinks))) for j in range(len(sinks)))
        self.nodes = nodes
        self.sinks = sinks
        self.spatial = transfers(nodes, sinks, identity_rows)
        self.contrast = transfers(nodes, sinks, HORIZONTAL)
        self.magnitude = [0.0] * (16 + len(nodes))
        self.radius = [0.0] * len(self.magnitude)

    def visit(self, node, mode, observed):
        operation_error = 0.0
        if node < 16:
            assert observed is not None
            before = observed
        else:
            left, right = self.nodes[node - 16]
            before = self.magnitude[identity(left)] + self.magnitude[identity(right)]
            operation_error = before * UNIT + MIN_ROUND
            before += operation_error
            if observed is not None:
                before = min(before, observed)
        narrowed = actual_radius(before, mode) if mode != FP32 else 0.0
        self.radius[node] = operation_error + narrowed
        self.magnitude[node] = before + narrowed

    def outputs(self, bias_peak):
        bias_round = [(self.magnitude[node] + bias_peak) * UNIT + MIN_ROUND for node in self.sinks]
        spatial = tuple(
            fsum(abs(coefficient) * error for coefficient, error in zip(row, self.radius, strict=True)) + bias
            for row, bias in zip(self.spatial, bias_round, strict=True)
        )
        contrast = tuple(
            fsum(abs(coefficient) * error for coefficient, error in zip(row, self.radius, strict=True)) + bias
            for row, bias in zip(self.contrast, (bias_round[0] + bias_round[1], bias_round[2] + bias_round[3]),
                                 strict=True)
        )
        return spatial, contrast

    def ideal(self, planes, bias):
        return tuple(
            [fsum([b, *(row[p] * planes[p][lane] for p in range(16) if row[p])]) for lane, b in enumerate(bias)]
            for row in self.spatial
        )


def rms_site(approximate_norm, error_norm, channels):
    """Bound RMSNorm discrepancy relative to the exact inverse on these operands."""
    regularizer = sqrt(channels * EPSILON)
    extended_norm = hypot(approximate_norm, regularizer)
    lower_norm = max(0.0, approximate_norm - error_norm)
    ratio = min(1.0, error_norm / extended_norm)
    if ratio < 1:
        # Maximum chord in the cone tangent to the ball around the observed
        # vector augmented with the fixed epsilon coordinate.
        chord = ratio * sqrt(2.0 / (1.0 + sqrt(1.0 - ratio*ratio)))
    else:
        chord = 2.0
    return channels * chord**2, channels * (lower_norm / hypot(lower_norm, regularizer))**2


def relative(error_energy, observed_energy):
    lower = max(0.0, sqrt(observed_energy) - sqrt(error_energy))
    return sqrt(error_energy) / lower if lower else None
