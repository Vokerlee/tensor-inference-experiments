"""Independently replay complete finite rounding laws and all risk decisions.

Uses direct polynomial evaluation with convolution/reduction in GF8, scalar
coin enumeration for moments, and binary-search rational root enclosures.
No producer, moment module, model, or random sampling is imported.
"""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def multiply(left, right):
    raw = 0
    for i in range(3):
        for j in range(3):
            if left & (1 << i) and right & (1 << j):
                raw ^= 1 << (i + j)
    for power in (4, 3):
        if raw & (1 << power):
            raw ^= 0b1011 << (power - 3)
    assert 0 <= raw < 8
    return raw


def upper_root(value):
    value = Fraction(value)
    grid = 2 ** 32
    target = value.numerator * grid * grid
    low, high = 0, target // value.denominator + 1
    while low < high:
        middle = (low + high) // 2
        if middle * middle * value.denominator >= target:
            high = middle
        else:
            low = middle + 1
    result = Fraction(low, grid)
    assert result * result >= value
    assert result == 0 or (result - Fraction(1, grid)) ** 2 < value
    return result


def average(histogram, column, power=1):
    count = sum(row[2] for row in histogram)
    return Fraction(sum(row[2] * row[column] ** power for row in histogram), count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    report = json.loads((args.directory / 'report.json').read_text())
    raw = (args.directory / report['statistics']).read_bytes()
    assert sha256(raw).hexdigest() == report['statistics_sha256']
    evidence = json.loads(gzip.decompress(raw))
    assert report['status'] == 'complete'
    assert evidence['unit_denominator'] == 64 and evidence['probability_denominator'] == 8
    assert evidence['field_polynomial'] == 0b1011 and evidence['field_indices'] == list(range(6))
    polynomial = []
    for a0, a1, a2, a3 in product(range(8), repeat=4):
        row = []
        for x in range(6):
            x2 = multiply(x, x)
            row.append(a0 ^ multiply(a1, x) ^ multiply(a2, x2) ^ multiply(a3, multiply(x2, x)))
        polynomial.append(row)
    for selected in combinations(range(6), 4):
        joint = Counter(tuple(row[i] for i in selected) for row in polynomial)
        assert len(joint) == 4096 and set(joint.values()) == {1}
    assert evidence['fourwise_projection_checks'] == 15
    independent = np.asarray(list(product(range(8), repeat=6)), dtype=np.int16)
    fourwise = np.asarray(polynomial, dtype=np.int16)
    accepted = decisions = outcomes = 0
    expected_cases = product(range(2), range(3), range(2))
    for fixture, expected_case in zip(evidence['fixtures'], expected_cases, strict=True):
        assert (fixture['weight_number'], fixture['input_number'], fixture['scale_number']) == expected_case
        x, steps, w = fixture['input_units'], fixture['step_units'], fixture['weight']
        scalar_errors, means, variances, fourths = [], [], [], []
        lower, counts = [], []
        for value, step in zip(x, steps):
            endpoint = value // step
            count = 8 * (value - endpoint * step) // step
            errors = [(endpoint + int(coin < count)) * step - value for coin in range(8)]
            mean = Fraction(sum(errors), 8)
            centered = [error - mean for error in errors]
            variance = sum(error * error for error in centered) / 8
            fourth = sum(error ** 4 for error in centered) / 8
            assert mean.denominator == 1
            scalar_errors.append(errors)
            means.append(mean)
            variances.append(variance)
            fourths.append(fourth)
            lower.append(endpoint)
            counts.append(count)
        assert fixture['lower_codes'] == lower and fixture['probability_counts'] == counts
        for key, values in [('bias_units', means), ('variance_units', variances), ('fourth_units', fourths)]:
            assert [Fraction(*item) for item in fixture[key]] == values
        for name, coins in [('fourwise', fourwise), ('independent', independent)]:
            errors = np.column_stack([np.asarray(table)[coins[:, i]] for i, table in enumerate(scalar_errors)])
            centered = errors - np.asarray([int(value) for value in means])
            total_squared = sum(np.square(sum(w[j][i] * errors[:, i] for i in range(6))) for j in range(2))
            centered_squared = sum(np.square(sum(w[j][i] * centered[:, i] for i in range(6))) for j in range(2))
            actual = Counter(zip(map(int, centered_squared), map(int, total_squared)))
            histogram = [[a, b, count] for (a, b), count in sorted(actual.items())]
            saved = fixture['laws'][name]
            assert histogram == saved['histogram'] and len(coins) == saved['outcomes']
            mean = average(histogram, 0)
            variance = average(histogram, 0, 2) - mean * mean
            assert mean == Fraction(*saved['centered_mean'])
            assert variance == Fraction(*saved['centered_variance'])
            assert average(histogram, 1) == Fraction(*saved['total_mean'])
            assert mean == Fraction(*fixture['envelope']['centered_mean'])
            assert variance == Fraction(*fixture['envelope']['centered_variance'])
            outcomes += len(coins)
        envelope = fixture['envelope']
        gamma = max(sum(abs(sum(a * b for a, b in zip(left, right))) for right in w) for left in w)
        diagonal = [sum(w[j][i] ** 2 for j in range(2)) for i in range(6)]
        mean_upper = sum(max(diagonal[start:start + 3]) * sum(variances[start:start + 3]) for start in (0, 3))
        fourth_upper = sum(max(diagonal[start:start + 3]) ** 2 * steps[start] ** 2 * sum(variances[start:start + 3]) for start in (0, 3))
        variance_upper = 2 * gamma * max(variances) * mean_upper + fourth_upper
        bias_cap = gamma * sum(Fraction(step * step, 64) for step in steps)
        bias_measured = gamma * sum(value * value for value in means)
        assert envelope['operator_squared_upper'] == gamma
        assert Fraction(*envelope['mean_upper']) == mean_upper
        assert Fraction(*envelope['variance_upper']) == variance_upper
        assert Fraction(*envelope['bias_cap_squared']) == bias_cap
        assert Fraction(*envelope['measured_bias_squared_upper']) == bias_measured
        for decision in fixture['decisions']:
            alpha = Fraction(*decision['alpha'])
            bias = bias_measured if decision['measured_bias'] else bias_cap
            radius = upper_root(bias) + upper_root(mean_upper + upper_root(variance_upper * (1 - alpha) / alpha))
            assert radius == Fraction(*decision['radius_upper_units'])
            threshold = decision['threshold_units']
            assert decision['accepted'] == (radius <= threshold)
            for name, law in fixture['laws'].items():
                risk = Fraction(sum(count for _, total, count in law['histogram'] if total > threshold ** 2), law['outcomes'])
                assert risk == Fraction(*decision['exact_failure_risks'][name])
                if decision['accepted']:
                    assert risk <= alpha
            decisions += 1
            accepted += decision['accepted']
    parity = evidence['parity_control']
    assert Fraction(*parity['independent']['mean']) == Fraction(*parity['threewise_parity']['mean']) == 4
    assert Fraction(*parity['independent']['variance']) == 24
    assert Fraction(*parity['threewise_parity']['variance']) == 48
    assert len(evidence['fixtures']) == report['fixtures'] == 12
    assert decisions == report['decisions'] == 648 and accepted == report['accepted']
    print(json.dumps(dict(status='complete', fixtures=12, independently_replayed_outcomes=outcomes,
                          decisions=decisions, accepted=accepted, projection_checks=15)))


if __name__ == '__main__':
    main()
