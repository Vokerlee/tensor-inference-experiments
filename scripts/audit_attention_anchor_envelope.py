"""Certify an attention value output when relative block gains are uncertain."""

import argparse
from fractions import Fraction
import gzip
from itertools import product
import json
from math import lcm
from pathlib import Path

from attention_value_certificate import PROTOCOL, heads
from whole_receiver_bounds import power_two


WIDTH = 64
BITS = (0, 2, 4, 8)
DIVISORS = (32, 128)


def block_summaries(probabilities, values, masked):
    blocks, pivots = [], []
    zero_mass = 0
    for start in range(0, len(probabilities), WIDTH):
        indices = [i for i in range(start, min(start + WIDTH, len(probabilities)))
                   if not masked or i % 128 < 64 or i % 8 < 4]
        p = [probabilities[i] for i in indices]
        weight = sum(p)
        if not weight:
            zero_mass += 1
            continue
        rows = [values[i] for i in indices]
        pivot = next(value for value in p if value > 0)
        blocks.append((weight, tuple(sum(x * y for x, y in zip(p, col, strict=True))
                                     for col in zip(*rows, strict=True))))
        pivots.append(pivot)
    unit = lcm(*pivots)
    mass = [entry[0] * (unit // pivot) for entry, pivot in zip(blocks, pivots, strict=True)]
    cols = list(zip(*(tuple(y * (unit // pivot) for y in entry[1])
                      for entry, pivot in zip(blocks, pivots, strict=True)), strict=True))
    exact = [Fraction(pivot, pivots[0]) for pivot in pivots]
    return mass, cols, exact, zero_mass


def bracket(value, bits):
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    exponent -= value < power_two(exponent)
    step = power_two(exponent - bits)
    low = (value // step) * step
    return low, low if low == value else low + step


def prepare(gains, bits):
    ranges = [bracket(gain, bits) for gain in gains]
    unit = lcm(*(x.denominator for x in gains),
               *(x.denominator for interval in ranges for x in interval))
    true = [int(x * unit) for x in gains]
    return true, [(int(lo * unit), int(hi * unit)) for lo, hi in ranges]


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def peak(values):
    return max(map(abs, values))


def max_linear(coefficients, ranges):
    return sum(c * (hi if c >= 0 else lo) for c, (lo, hi) in
               zip(coefficients, ranges, strict=True))


def assess(mass, columns, ranges, divisor):
    middle = [lo + hi for lo, hi in ranges]
    z = dot(mass, middle)
    numerator = [dot(col, middle) for col in columns]
    scale = divisor + 1
    allowance = peak(numerator)
    lower_mass = dot(mass, [lo for lo, _ in ranges])
    assert lower_mass > 0 and z > 0
    box = True
    worst = 0
    witness = None
    for n, col in zip(numerator, columns, strict=True):
        base = [z * v - n * m for v, m in zip(col, mass, strict=True)]
        right = [scale * x - allowance * m for x, m in zip(base, mass, strict=True)]
        left = [-scale * x - allowance * m for x, m in zip(base, mass, strict=True)]
        for side in (right, left):
            violation = max_linear(side, ranges)
            if violation > worst:
                worst, witness = violation, side
        independent = max(max_linear(base, ranges), max_linear([-x for x in base], ranges))
        box &= scale * independent <= allowance * lower_mass
    assert not box or witness is None
    return witness, box, numerator, z, allowance


def reveal_order(mass, columns, true, initial, divisor, policy):
    ranges = list(initial)
    full_mass = dot(mass, true)
    full = [dot(column, true) for column in columns]
    reference_peak = peak(full)
    selected = []
    snapshots = []
    while True:
        witness, box, current, denominator, allowance = assess(mass, columns, ranges, divisor)
        error = peak([a * full_mass - b * denominator for a, b in zip(current, full, strict=True)])
        actual = divisor * error <= denominator * reference_peak
        if witness is None:
            assert (divisor + 1) * error <= full_mass * allowance and actual
        snapshots.append(dict(joint=witness is None, separate=box, actual=actual,
                              relative=float(Fraction(error, denominator * reference_peak))))
        if witness is None:
            break
        index = max(range(len(mass)), key=lambda i:
                    (ranges[i][1] - ranges[i][0]) * (abs(witness[i]) if policy == "value" else mass[i]))
        assert ranges[index][0] < ranges[index][1]
        ranges[index] = (true[index], true[index])
        selected.append(index)
    return dict(revealed=selected, first=snapshots[0], last=snapshots[-1],
                coefficient_terms=2 * len(columns) * len(mass) * len(snapshots))


def controls():
    count = 0
    for mass in ([1, 1, 1], [1, 2, 5]):
        for column in product((-3, -1, 0, 2, 5), repeat=3):
            for ranges in ([(1, 1), (1, 2), (3, 5)], [(1, 4), (2, 3), (1, 4)]):
                for divisor in (1, 2, 8):
                    witness, _, y, z, pad = assess(mass, [column], ranges, divisor)
                    limit = Fraction(pad, (divisor + 1) * z)
                    center = Fraction(y[0], z)
                    maximum = max(abs(Fraction(dot(column, weights), dot(mass, weights)) - center)
                                  for weights in product(*ranges))
                    assert (witness is None) == (maximum <= limit)
                    count += 1
    return count


def inspect(source, queries, values):
    records = []
    for masked, query in product((False, True), range(len(queries))):
        mass, columns, gains, zero_mass = block_summaries(queries[query], values, masked)
        identity = dict(source=source, masked=masked, query=query, blocks=len(mass), zero_mass=zero_mass)
        if not mass:
            records.append(dict(**identity, status="empty-archived-mass"))
            continue
        full = [sum(a * x for a, x in zip(col, gains, strict=True)) for col in columns]
        full_mass = sum(a * x for a, x in zip(mass, gains, strict=True))
        local_mass = sum(mass)
        uncorrected = peak([sum(col) * full_mass - y * local_mass
                            for col, y in zip(columns, full, strict=True)])
        direct = float(uncorrected / (local_mass * peak(full)))
        metrics = {}
        for bits in BITS:
            true, ranges = prepare(gains, bits)
            for divisor in DIVISORS:
                metrics[f"{bits}/{divisor}"] = {
                    policy: reveal_order(mass, columns, true, ranges, divisor, policy)
                    for policy in ("mass", "value")
                }
        records.append(dict(**identity, status="compared", uncorrected=direct, metrics=metrics))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = controls()
    cases = []
    for source, queries, values, _, _ in heads(json.loads(PROTOCOL.read_bytes())):
        cases.extend(inspect(source, queries, values))
        print(f"Head {source} complete", flush=True)
    assert len(cases) == 96
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = dict(controls=checks, cases=cases)
    args.output.write_bytes(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))


if __name__ == "__main__":
    main()
