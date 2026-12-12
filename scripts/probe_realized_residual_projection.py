"""Finite joint-output projection, stronger controls and mask geometry.

No new neural samples or stochastic draws. All references are offline exact
oracles. Coefficient/statistic/interval delivery remains paid and unmeasured.
"""

import argparse
from collections import Counter
from fractions import Fraction as F
import gzip
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path

from experiment_evidence import save_report, source_provenance
from probe_covariance_bias_correction import serializable
from probe_norm_probe_sampling import capsule
from realized_residual_projection import evaluate, witnesses


ROOT = Path(__file__).resolve().parents[1]
PARENT = '2026-12-12-deterministic-bias-control'


def finite_cases(archive, previous):
    primary = 0
    with archive.open(previous['statistics']) as stream, gzip.GzipFile(fileobj=stream) as compressed, \
            io.TextIOWrapper(compressed, encoding='utf-8') as text:
        for line in text:
            old = json.loads(line)
            if old['domain'] != 'quarter_exhaustive':
                continue
            primary += 1
            source = tuple(map(F, old['source']))
            for activation in ('identity', 'relu'):
                yield dict(domain='quarter_rne', probability=F(1), source=source,
                    codes=tuple(round(x) for x in source), u=tuple(old['u']), v=tuple(old['v']),
                    groups=tuple(tuple(g) for g in old['groups']), activation=activation,
                    parent_index=old['index'], previous_bias=old if activation == 'identity' else None)
    assert primary == 7938
    rows = list(product((-1, 0, 1), repeat=2))
    groupings = (((0, 1),), ((0,), (1,)))
    for domain, outcomes in (('shared_coin', ((0, 0), (1, 1))), ('opposed_coin', ((0, 1), (1, 0)))):
        for u, v, groups, activation, codes in product(rows, rows, groupings, ('identity', 'relu'), outcomes):
            yield dict(domain=domain, probability=F(1, 2), source=(F(1, 2), F(1, 2)), codes=codes,
                u=u, v=v, groups=groups, activation=activation, parent_index=None, previous_bias=None)
    for code, probability in ((0, F(3, 4)), (1, F(1, 4))):
        for activation in ('identity', 'relu'):
            yield dict(domain='finite_bias', probability=probability, source=(F(7, 16),), codes=(code,),
                u=(1,), v=(1,), groups=((0,),), activation=activation, parent_index=None, previous_bias=None)
    for source, sign, activation in product((F(-7, 4), F(7, 4)), (-1, 1), ('identity', 'relu')):
        yield dict(domain='clipping', probability=F(1), source=(source,), codes=(-1 if source < 0 else 1,),
            u=(1,), v=(sign,), groups=((0,),), activation=activation, parent_index=None, previous_bias=None)


def accumulate(bucket, record):
    errors = record['squared_error']
    p = record['probability']
    bucket['cases'] += 1
    bucket['probability_sum'] += p
    bucket['zero_reference'] += record['reference'] == 0
    bucket['nonzero_movement'] += record['candidate'] != record['corrected']
    bucket['strict_gain'] += errors['joint_projection'] < errors['uncorrected']
    bucket['mean_only_harm'] += errors['mean_only'] > errors['uncorrected']
    bucket['separate_projection_harm'] += errors['separate_projection'] > errors['uncorrected']
    bucket['joint_beats_mean_only'] += errors['joint_projection'] < errors['mean_only']
    bucket['mean_only_beats_joint'] += errors['mean_only'] < errors['joint_projection']
    for method, error in errors.items():
        bucket[method + '_weighted_sum'] += p * error
    if record['pre_output_bias_squared_error'] is not None:
        before = record['pre_output_bias_squared_error']
        bucket['previous_bias_comparable'] += 1
        bucket['joint_beats_previous_bias'] += errors['joint_projection'] < before
        bucket['previous_bias_beats_joint'] += before < errors['joint_projection']
        bucket['previous_bias_weighted_sum'] += p * before


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / 'results')
    provenance = source_provenance(ROOT, (Path(__file__).name, 'realized_residual_projection.py',
        'covariance_bias_correction.py', 'probe_covariance_bias_correction.py', 'probe_norm_probe_sampling.py',
        'experiment_evidence.py'))
    args.output.mkdir(parents=True, exist_ok=False)
    manifest, archive = capsule(PARENT)
    previous = json.loads(archive.read('report.json'))
    assert previous['status'] == 'complete'
    assert sha256(archive.read(previous['statistics'])).hexdigest() == previous['statistics_sha256']
    report = dict(status='running', scope=__doc__, **provenance, records=0,
        parents={PARENT: manifest['capsule_sha256']},
        domains=dict(quarter_rne=15876, shared_coin=648, opposed_coin=648, finite_bias=4, clipping=8),
        arithmetic='Exact rational identity/ReLU contracts, zero device/reference allowances; native endpoint construction and all other activations unvalidated',
        controls='Joint output clamp versus unchanged output, mean-only reconstruction, independent preactivation projection and expensive exact reference oracle; old pre-output bias correction only for applicable identity cases',
        aggregation='Weighted finite outcome sums per named fixture family; overlapping cases are not estimates of neural prevalence',
        online_information='Realized residual group mean/min/max, prepared row S/D and useful already-computed LOW projections. No added receiving GEMM.',
        dataflow='4HG ideal coefficients for two projections; O(K) residual statistics, O(HG) scalar control and output interval/clamp. All coefficients, metadata, ports, buffers and service cadence are paid, not measured here.',
        witnesses=serializable(witnesses()),
        no_new_weights_models_random_draws_or_runtime_reference_gemm=True,
        native_neural_quality_energy_schedule_or_novelty_validated=False)
    save_report(args.output / 'report.json', report)
    buckets = {}
    filename = args.output / 'cases.jsonl.gz'
    with filename.open('wb') as stream, gzip.GzipFile(filename='', mode='wb', fileobj=stream, mtime=0) as compressed:
        for index, spec in enumerate(finite_cases(archive, previous)):
            result = evaluate(spec['source'], spec['codes'], spec['u'], spec['v'], spec['groups'], spec['activation'])
            old = spec['previous_bias']
            prior_error = None
            if old is not None:
                prior_error = (result['candidate'] - F(old['full_shift']) - result['reference']) ** 2
                assert prior_error == F(old['mse']['full_guard'])
            record = dict(index=index, domain=spec['domain'], probability=spec['probability'],
                parent_index=spec['parent_index'], pre_output_bias_squared_error=prior_error, **result)
            key = spec['domain'] + ':' + spec['activation'] + ':groups' + str(len(spec['groups']))
            accumulate(buckets.setdefault(key, Counter()), record)
            compressed.write((json.dumps(serializable(record), separators=(',', ':')) + '\n').encode())
            report['records'] = index + 1
            if (index + 1) % 4000 == 0:
                save_report(args.output / 'report.json', report)
                print(dict(completed=index + 1, domain=spec['domain']), flush=True)
    assert report['records'] == 17184
    report.update(status='complete', statistics=filename.name, statistics_sha256=sha256(filename.read_bytes()).hexdigest(),
                  summary=serializable(buckets))
    save_report(args.output / 'report.json', report)
    print(json.dumps(report['summary']), flush=True)
    archive.close()


if __name__ == '__main__':
    main()
