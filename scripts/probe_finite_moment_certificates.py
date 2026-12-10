"""Exhaust finite random laws for fixed-input output-error certificates.

Twelve small rational fixtures, complete degree-three GF8 seeds and complete
independent coin tuples. This tests mathematics, not neural quality or energy.
"""

import argparse
from fractions import Fraction
import gzip
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import source_provenance
from finite_moment_quantization import (fourwise_gf8, moment_envelope,
                                       quantizer_parameters, rational_json, risk_radius)


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ((-19, -7, -1, 3, 11, 25), (1, 3, 7, 9, 17, 31), (8, -8, 24, -24, 16, -16))
WEIGHTS = (((1, -1, 2, -2, 1, 0), (0, 1, -1, 1, 2, -2)), ((1,) * 6, (1,) * 6))
SCALES = ((16,) * 6, (16,) * 3 + (32,) * 3)
ALPHAS = (Fraction(1, 2), Fraction(1, 10), Fraction(1, 100))
THRESHOLDS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def empirical_moments(values):
    maximum = int(values.max(initial=0))
    assert maximum * maximum * len(values) < 2 ** 63
    mean = Fraction(int(values.sum(dtype=np.int64)), len(values))
    variance = Fraction(int(np.square(values).sum(dtype=np.int64)), len(values)) - mean * mean
    return mean, variance


def law_statistics(coins, lower, counts, steps, inputs, bias, weight):
    sampled = np.asarray(lower) * steps + (coins < counts) * steps
    delta = sampled - inputs
    centered = delta - bias
    error_squared = np.square(delta @ weight.T).sum(axis=1)
    centered_squared = np.square(centered @ weight.T).sum(axis=1)
    mean, variance = empirical_moments(centered_squared)
    total_mean, _ = empirical_moments(error_squared)
    pairs, frequencies = np.unique(np.stack((centered_squared, error_squared), axis=1),
                                   axis=0, return_counts=True)
    histogram = np.column_stack((pairs, frequencies)).tolist()
    return dict(outcomes=len(coins), centered_mean=mean, centered_variance=variance,
                total_mean=total_mean, histogram=histogram)


def parity_control():
    independent = [sum(row) ** 2 for row in product((-1, 1), repeat=4)]
    parity = [(a + b + c + a * b * c) ** 2 for a, b, c in product((-1, 1), repeat=3)]
    result = {}
    for name, values in [('independent', independent), ('threewise_parity', parity)]:
        mean = Fraction(sum(values), len(values))
        variance = Fraction(sum(value * value for value in values), len(values)) - mean * mean
        result[name] = dict(outcomes=len(values), squared_sum_values=values,
                            mean=mean, variance=variance)
    assert result['independent']['mean'] == result['threewise_parity']['mean'] == 4
    assert result['independent']['variance'] == 24
    assert result['threewise_parity']['variance'] == 48
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.relative_to(ROOT / 'results')
    provenance = source_provenance(ROOT, (
        Path(__file__).name, 'finite_moment_quantization.py',
        'experiment_evidence.py', 'array_evidence_audit.py'
    ))
    output.mkdir(parents=True, exist_ok=False)
    fourwise = np.asarray(fourwise_gf8(tuple(range(6))), dtype=np.int16)
    independent = np.indices((8,) * 6, dtype=np.int16).reshape(6, -1).T
    assert fourwise.shape == (4096, 6) and independent.shape == (262144, 6)
    for indices in combinations(range(6), 4):
        codes = fourwise[:, indices] @ np.array((1, 8, 64, 512))
        assert np.array_equal(np.sort(codes), np.arange(4096))
    fixtures = []
    for weight_number, weight in enumerate(WEIGHTS):
        for input_number, inputs in enumerate(INPUTS):
            for scale_number, steps in enumerate(SCALES):
                lower, counts, bias, variance, fourth = quantizer_parameters(inputs, steps, 8)
                envelope = moment_envelope(weight, steps, 8, bias, variance, fourth)
                assert all(value.denominator == 1 for value in bias)
                laws = {}
                for name, coins in [('fourwise', fourwise), ('independent', independent)]:
                    record = law_statistics(coins, np.asarray(lower), np.asarray(counts),
                                            np.asarray(steps), np.asarray(inputs),
                                            np.asarray([int(value) for value in bias]), np.asarray(weight))
                    assert record['centered_mean'] == envelope['centered_mean']
                    assert record['centered_variance'] == envelope['centered_variance']
                    assert record['total_mean'] == envelope['centered_mean'] + envelope['output_bias_squared']
                    laws[name] = record
                decisions = []
                for alpha in ALPHAS:
                    for measured_bias in (False, True):
                        radius = risk_radius(envelope, alpha, measured_bias=measured_bias)
                        for threshold in THRESHOLDS:
                            accepted = radius <= threshold
                            risks = {}
                            for name, law in laws.items():
                                failed = sum(count for _, total, count in law['histogram']
                                             if total > threshold * threshold)
                                risk = Fraction(failed, law['outcomes'])
                                if accepted:
                                    assert risk <= alpha
                                risks[name] = risk
                            decisions.append(dict(alpha=alpha, measured_bias=measured_bias,
                                                  threshold_units=threshold, radius_upper_units=radius,
                                                  accepted=accepted, exact_failure_risks=risks))
                fixtures.append(dict(weight_number=weight_number, input_number=input_number,
                                     scale_number=scale_number, weight=weight, input_units=inputs,
                                     step_units=steps, lower_codes=lower, probability_counts=counts,
                                     bias_units=bias, variance_units=variance, fourth_units=fourth,
                                     envelope=envelope, laws=laws, decisions=decisions))
    evidence = dict(unit_denominator=64, probability_denominator=8, field_polynomial=0b1011,
                    field_indices=list(range(6)), coefficient_order='a0,a1,a2,a3 lexicographic',
                    fourwise_projection_checks=15, fixtures=fixtures, parity_control=parity_control())
    attachment = output / 'statistics.json.gz'
    attachment.write_bytes(gzip.compress(json.dumps(rational_json(evidence), separators=(',', ':'),
                                                   sort_keys=True).encode(), mtime=0))
    report = dict(status='complete', **provenance, scope=__doc__, fixtures=len(fixtures),
                  seed_outcomes_per_fixture={'fourwise': 4096, 'independent': 262144},
                  decisions=len(fixtures) * len(ALPHAS) * 2 * len(THRESHOLDS),
                  accepted=sum(row['accepted'] for fixture in fixtures for row in fixture['decisions']),
                  statistics=attachment.name, statistics_sha256=digest(attachment),
                  limitations=['Complete small finite laws only; no neural-network guarantee',
                               'Classical moments, Cantelli and polynomial independence; no generic novelty claim',
                               'No streaming controller, finite-word hardware or useful-width opportunity established',
                               'Fresh seed independence from input/policy is required; ordinary PRNG reuse is not certified',
                               'No target timing, energy, new models or captures'])
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
