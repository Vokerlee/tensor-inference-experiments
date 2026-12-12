"""Exhaustive exact bilinear correction controls, including finite-P drift.

These are named finite fixtures, not a neural workload or measured hardware.
All moment calculations are offline; only grouped interval statistics describe
the proposed online algorithm. Native correction rounding remains unvalidated.
"""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path

from covariance_bias_correction import cases, evaluate
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def serializable(value):
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, dict):
        return {key: serializable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [serializable(item) for item in value]
    return value


def accumulate(bucket, record):
    errors = record['mse']
    bucket['cases'] += 1
    bucket['zero_reference'] += record['reference'] == 0
    bucket['source_biased'] += not record['source_centered']
    bucket['nonzero_full_shift'] += record['full_shift'] != 0
    bucket['full_strict_gain'] += errors['full_guard'] < errors['uncorrected']
    bucket['full_matches_oracle'] += errors['full_guard'] == errors['exact_bias_oracle']
    bucket['covariance_guard_harm'] += errors['covariance_guard'] > errors['uncorrected']
    bucket['unguarded_covariance_harm'] += errors['unguarded_covariance'] > errors['uncorrected']
    bucket['unguarded_full_harm'] += errors['unguarded_full'] > errors['uncorrected']
    for method, mse in errors.items():
        bucket[method + '_sum'] += mse
        bucket[method + '_beats_rne'] += mse < errors['rne']
        bucket[method + '_worse_rne'] += mse > errors['rne']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / 'results')
    provenance = source_provenance(ROOT, (Path(__file__).name, 'covariance_bias_correction.py', 'experiment_evidence.py'))
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', scope=__doc__, **provenance, records=0,
        parameters=dict(step=1, probability_resolution=4, coins='Independent uniform four-symbol coordinate coins; SAME quantized source reused by both rows'),
        domains=dict(quarter_exhaustive=7938, sixteenth_controls=3750, scalar_finite_bias=225),
        nearest_control='Exact ties-to-even integer rounding on the same step; original input reference, including zero references',
        overlap='Fine and quarter grids intentionally overlap under different named controls; counts are not independent prevalence samples',
        online_path='Prepare group S/D for U,V and their elementwise product. Gather means/ranges of source,beta,centered variance before coins; form bias interval and shrink toward zero.',
        work_scope=dict(centered_metadata='2*H*G coefficients', finite_bias_metadata='6*H*G coefficients',
            centered_weighted_reductions='2 per output, each G terms', finite_bias_weighted_reductions='10 per output, each G terms; plus scalar product/radius/shrink operations',
            independent_branch_control='Two independent source quantizations; its randomness/encoding/operand duplication is not free'),
        no_new_weights_models_random_banks_or_runtime_reference_gemm=True,
        native_epilogue_rng_network_energy_schedule_or_novelty_validated=False)
    save_report(args.output / 'report.json', report)
    buckets = {}
    filename = args.output / 'cases.jsonl.gz'
    with filename.open('wb') as stream, gzip.GzipFile(filename='', mode='wb', fileobj=stream, mtime=0) as compressed:
        for index, (domain, source, u, v, groups) in enumerate(cases()):
            record = dict(index=index, domain=domain, **evaluate(source, u, v, groups))
            key = domain + ':groups' + str(len(groups))
            accumulate(buckets.setdefault(key, Counter()), record)
            compressed.write((json.dumps(serializable(record), separators=(',', ':')) + '\n').encode())
            report['records'] = index + 1
            if (index + 1) % 1000 == 0:
                save_report(args.output / 'report.json', report)
                print(dict(completed=index + 1, domain=domain), flush=True)
    assert report['records'] == 11913
    report.update(status='complete', statistics=filename.name,
        statistics_sha256=sha256(filename.read_bytes()).hexdigest(), summary=serializable(buckets))
    save_report(args.output / 'report.json', report)
    print(json.dumps(report['summary']), flush=True)


if __name__ == '__main__':
    main()
