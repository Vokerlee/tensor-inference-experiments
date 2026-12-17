"""Compile disjoint signed output projections into scalar source reductions."""

from dataclasses import dataclass
from fractions import Fraction

from paired_prefix_bound import guarded_unit_quadratic, nonnegative_unit_quadratic, pair_energy


@dataclass(frozen=True)
class Probe:
    groups: tuple
    folded: tuple
    offset: tuple
    size: int

    def observe_output(self, output):
        return tuple(sum(sign * output[lane] for lane, sign in group) for group in self.groups)

    def observe_source(self, inputs, start=0, prefix=None):
        base = self.offset if prefix is None else prefix
        return tuple(prior + dot(row[start:], inputs) for row, prior in zip(self.folded, base, strict=True))


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def compile_probe(weights, bias, rank, mode):
    """Choose groups from weights alone, using output coordinates or signed sums."""
    width = len(weights)
    assert width % rank == 0 and mode in ("lane", "signed")
    stride = width // rank
    groups = []
    for start in range(0, width, stride):
        lanes = range(start, start + stride)
        pivot = max(lanes, key=lambda lane: dot(weights[lane], weights[lane]))
        if mode == "lane":
            groups.append(((pivot, 1),))
        else:
            groups.append(tuple((lane, 1 if dot(weights[lane], weights[pivot]) >= 0 else -1)
                                for lane in lanes))
    folded = tuple(tuple(sum(sign * weights[lane][index] for lane, sign in group)
                         for index in range(len(weights[0]))) for group in groups)
    offset = tuple(sum(sign * bias[lane] for lane, sign in group) for group in groups)
    return Probe(tuple(groups), folded, offset, len(groups[0]))


def fixed_coefficients(probe, bits):
    """Round folded rows and bias to one dyadic scale and measure residual energy."""
    peak = max(abs(value) for row in probe.folded for value in row)
    exponent = max(0, peak.bit_length() - bits + 1)
    limit = (1 << (bits - 1)) - 1
    while round(Fraction(peak, 1 << exponent)) > limit:
        exponent += 1
    scale = 1 << exponent
    rows = tuple(tuple(round(Fraction(value, scale)) for value in row) for row in probe.folded)
    bias = tuple(round(Fraction(value, scale)) for value in probe.offset)
    residual = sum((x - scale * y)**2 for full, approx in zip(probe.folded, rows, strict=True)
                   for x, y in zip(full, approx, strict=True))
    residual += sum((x - scale * y)**2 for x, y in zip(probe.offset, bias, strict=True))
    return Probe(probe.groups, rows, bias, probe.size), exponent, residual


def residual_weights(weights, probe, skip):
    correction = {lane: (folded, sign) for group, folded in zip(probe.groups, probe.folded, strict=True)
                  for lane, sign in group}
    rows = []
    for lane, weights_slice in enumerate(weights):
        if lane in correction:
            folded, sign = correction[lane]
            rows.append(tuple(probe.size * full - sign * c
                              for full, c in zip(weights_slice[skip:], folded[skip:], strict=True)))
        else:
            rows.append(tuple(probe.size * value for value in weights_slice[skip:]))
    return tuple(rows)


def guard(left, right, error, residual_energy, full_cap, complement_cap, size, divisor, side):
    """Check a reference floor and an error ceiling at every signed coefficient."""
    a, b, c = pair_energy(left, right)
    scale = size * size
    error_bound = full_cap * residual_energy * scale
    if complement_cap is not None:
        error_bound = min(error_bound, size * dot(error, error) + complement_cap * residual_energy)
    slack = (size * a - divisor**2 * error_bound, side * size * b, size * c)
    return nonnegative_unit_quadratic(slack), error_bound


def one_ratio_guard(anchor, discrepancy, error, divisor, side, numerator, denominator):
    """Use one rational Young ratio with an outward signed 30-bit quadratic."""
    weight = numerator + denominator
    a, b, c = (numerator * denominator * x - numerator * weight * y
               - denominator * weight * divisor**2 * z
               for x, y, z in zip(anchor, discrepancy, error, strict=True))
    return guarded_unit_quadratic((a, side * b, c), 30)
