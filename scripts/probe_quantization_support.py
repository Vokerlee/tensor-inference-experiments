"""Exhaust a small rational domain for compressed weight-moment envelopes.

This verifies a classical support construction; it does not simulate a rounding
law or prove a novel controller, hardware implementation, task accuracy or
energy savings. The fourth-named fields are squared-coefficient linear proxies,
not complete fourth moments of a receiving matrix multiplication's error.
"""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from experiment_evidence import source_provenance
from quantization_support import fractional_support, prepare_support, support_upper


ROOT = Path(__file__).resolve().parents[1]


def rational(value):
    value = Fraction(value)
    return f'{value.numerator}/{value.denominator}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / 'results')
    args.output.mkdir(parents=True, exist_ok=False)
    provenance = source_provenance(ROOT, (
        Path(__file__).name, 'quantization_support.py', 'experiment_evidence.py'
    ))
    snapshot = args.output / 'executed-source'
    snapshot.mkdir()
    for name in provenance['source_sha256']:
        (snapshot / name).write_bytes((ROOT / 'scripts' / name).read_bytes())
    histograms = {name: Counter() for name in (
        'mean_reduction', 'metadata_gap', 'information_gap', 'fourth_metadata_gap'
    )}
    witnesses = {}
    statistics_hash = sha256()
    cases = improvements = 0
    domain = [Fraction(index, 4) for index in range(5)]
    for coefficients in product((0, 1, 4), repeat=4):
        sparse_table = prepare_support(coefficients, (0, 1, 4))
        full_table = prepare_support(coefficients)
        squared = tuple(value * value for value in coefficients)
        squared_table = prepare_support(squared, (0, 1, 4))
        for variance in product(domain, repeat=4):
            total, maximum = sum(variance), max(variance)
            actual = sum(d * v for d, v in zip(coefficients, variance))
            full = fractional_support(coefficients, total, maximum)
            sparse = support_upper(sparse_table, total, maximum)
            baseline = max(coefficients) * total
            assert actual <= full <= sparse <= baseline
            assert support_upper(full_table, total, maximum) == full
            actual_fourth = sum(d * v for d, v in zip(squared, variance))
            tight_fourth = fractional_support(squared, total, maximum)
            two_table = support_upper(squared_table, total, maximum)
            one_table = max(coefficients) * sparse
            assert actual_fourth <= tight_fourth <= two_table <= one_table
            assert one_table <= max(coefficients) ** 2 * total
            case_record = [
                list(coefficients), list(map(rational, variance)),
                *map(rational, (actual, full, sparse, baseline, actual_fourth,
                                tight_fourth, two_table, one_table)),
            ]
            statistics_hash.update(
                (json.dumps(case_record, separators=(',', ':')) + '\n').encode('utf-8')
            )
            gaps = dict(mean_reduction=baseline - sparse, metadata_gap=sparse - full,
                        information_gap=full - actual,
                        fourth_metadata_gap=two_table - tight_fourth)
            for name, value in gaps.items():
                histograms[name][rational(value)] += 1
                if name not in witnesses or value > Fraction(witnesses[name]['gap']):
                    witnesses[name] = dict(gap=rational(value), coefficients=coefficients,
                                           variance=list(map(rational, variance)))
            improvements += sparse < baseline
            cases += 1
    assert cases == 50625
    report = dict(status='complete', **provenance, scope=__doc__,
                  source_snapshot_directory='executed-source',
                  quantity_contract={
                      'linear_target': 'sum_i d_i * v_i',
                      'squared_coefficient_target': 'sum_i d_i**2 * v_i',
                      'full_fourth_moment_validated': False,
                      'rounding_law_validated': False,
                  },
                  coefficients=[0, 1, 4], variances=list(map(rational, domain)), dimension=4,
                  sparse_ranks=[0, 1, 4], cases=cases, strict_improvements=improvements,
                  per_case_statistics_sha256=statistics_hash.hexdigest(),
                  per_case_statistics_encoding='compact UTF-8 JSON arrays, LF per case',
                  per_case_statistics_fields=[
                      'coefficients', 'variance', 'actual', 'full', 'sparse', 'baseline',
                      'actual_fourth', 'tight_fourth', 'two_table', 'one_table',
                  ],
                  histograms={key: dict(sorted(value.items())) for key, value in histograms.items()},
                  witnesses=witnesses)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(status='complete', cases=cases, strict_improvements=improvements)))


if __name__ == '__main__':
    main()
