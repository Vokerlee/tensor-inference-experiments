"""Independent exact reference endpoints, outcomes and complete-domain audit."""

import argparse
from collections import Counter
from fractions import Fraction as F
import gzip
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path
import subprocess

from audit_covariance_bias_correction import enclosure, linear
from audit_native_generic_gate import parent


ROOT = Path(__file__).resolve().parents[1]


def signature(record):
    return (record['domain'], tuple(map(F, record['source'])), tuple(map(F, record['codes'])),
            tuple(record['u']), tuple(record['v']), tuple(tuple(g) for g in record['groups']), record['activation'])


def expected_cases(archive, previous):
    expected = {}
    with archive.open(previous['statistics']) as stream, gzip.GzipFile(fileobj=stream) as compressed, \
            io.TextIOWrapper(compressed, encoding='utf-8') as text:
        for line in text:
            old = json.loads(line)
            if old['domain'] != 'quarter_exhaustive':
                continue
            x = tuple(map(F, old['source']))
            for activation in ('identity', 'relu'):
                key = ('quarter_rne', x, tuple(F(round(z)) for z in x), tuple(old['u']), tuple(old['v']),
                       tuple(tuple(g) for g in old['groups']), activation)
                expected[key] = (F(1), old['index'], F(old['mse']['full_guard']) if activation == 'identity' else None)
    rows = list(product((-1, 0, 1), repeat=2))
    groupings = (((0, 1),), ((0,), (1,)))
    for domain, outcomes in (('shared_coin', ((0, 0), (1, 1))), ('opposed_coin', ((0, 1), (1, 0)))):
        for u, v, groups, activation, q in product(rows, rows, groupings, ('identity', 'relu'), outcomes):
            expected[(domain, (F(1, 2), F(1, 2)), tuple(map(F, q)), u, v, groups, activation)] = (F(1, 2), None, None)
    for q, probability in ((0, F(3, 4)), (1, F(1, 4))):
        for activation in ('identity', 'relu'):
            expected[('finite_bias', (F(7, 16),), (F(q),), (1,), (1,), ((0,),), activation)] = (probability, None, None)
    for x, v, activation in product((F(-7, 4), F(7, 4)), (-1, 1), ('identity', 'relu')):
        expected[('clipping', (x,), (F(-1 if x < 0 else 1),), (1,), (v,), ((0,),), activation)] = (F(1), None, None)
    assert len(expected) == 17184
    return expected


def audit_case(record):
    _, x, q, u, v, groups, kind = signature(record)
    assert kind in ('identity', 'relu')

    def phi(value):
        return value if kind == 'identity' or value > 0 else F(0)

    def project(value, lower, upper):
        return lower if value < lower else upper if value > upper else value

    residual = tuple(a - b for a, b in zip(q, x, strict=True))
    assert tuple(map(F, record['residual'])) == residual
    tu, au, mu = enclosure(u, residual, groups)
    tv, av, mv = enclosure(v, residual, groups)
    for name, metadata in (('metadata_u', mu), ('metadata_v', mv)):
        assert [tuple(map(F, pair)) for pair in record[name]] == metadata
    for group, stats in zip(groups, record['group_statistics'], strict=True):
        assert F(stats['mean']) == sum(residual[i] for i in group) / len(group)
        assert F(stats['minimum']) == min(residual[i] for i in group)
        assert F(stats['maximum']) == max(residual[i] for i in group)
    p, r = linear(u, q), linear(v, q)
    assert tuple(map(F, record['projected'])) == (p, r)
    assert [tuple(map(F, pair)) for pair in record['receiving_error_center_radius']] == [(tu, au), (tv, av)]
    ru, rv = (p - tu - au, p - tu + au), (r - tv - av, r - tv + av)
    assert [tuple(map(F, pair)) for pair in record['reference_projections']] == [ru, rv]
    corners = [phi(a) * b for a, b in product(ru, rv)]
    lower, upper = min(corners), max(corners)
    assert tuple(map(F, record['reference_interval'])) == (lower, upper)
    candidate, reference = phi(p) * r, phi(linear(u, x)) * linear(v, x)
    corrected = project(candidate, lower, upper)
    assert lower <= reference <= upper
    mean_only = phi(p - tu) * (r - tv)
    separate = phi(project(p, *ru)) * project(r, *rv)
    for name, value in (('candidate', candidate), ('reference', reference), ('corrected', corrected),
                        ('mean_only', mean_only), ('separate_projection', separate)):
        assert F(record[name]) == value
    errors = {name: (value - reference) ** 2 for name, value in
        (('uncorrected', candidate), ('joint_projection', corrected), ('mean_only', mean_only),
         ('separate_projection', separate), ('reference_oracle', reference))}
    assert {key: F(value) for key, value in record['squared_error'].items()} == errors
    assert min(candidate, reference) <= corrected <= max(candidate, reference)
    assert errors['joint_projection'] <= errors['uncorrected'] - (corrected - candidate) ** 2
    no_action = abs(tu) <= au and abs(tv) <= av
    if no_action:
        assert candidate == corrected
    return errors, reference, candidate, corrected, no_action


def audit_witnesses(record):
    assert {(r['width'], r['active']) for r in record['padding']} == {(n, m) for n in (128, 256) for m in (9, 25)}
    for r in record['padding']:
        n, m = r['width'], r['active']
        center, radius, reference = F(m * m, 4 * n), F(m, 4) - F(m * m, 4 * n), -F(m, 4)
        physical, logical = r['physical'], r['logical']
        assert F(physical['center']) == center and F(physical['radius']) == radius
        assert [tuple(map(F, pair)) for pair in physical['metadata']] == [(F(m), 2 * m * (1 - F(m, n)))]
        assert tuple(map(F, physical['reference_interval'])) == (-center - radius, -center + radius)
        assert F(physical['candidate']) == F(physical['corrected']) == 0
        assert F(physical['reference']) == F(logical['reference']) == F(logical['corrected']) == reference
        assert tuple(map(F, logical['reference_interval'])) == (reference, reference)
        assert r['source_only_bytes_if_padding_implicit'] == dict(bf16=2 * m, int8_plus_12byte_header=m + 12)
    assert len(record['linear_permutations']) == 2
    for r, reference in zip(record['linear_permutations'], (F(1, 2), F(-1, 2)), strict=True):
        assert F(r['center']) == F(r['candidate']) == F(r['corrected']) == 0
        assert F(r['radius']) == F(1, 2) and F(r['reference']) == reference
        assert tuple(map(F, r['reference_interval'])) == (-F(1, 2), F(1, 2))
    r = record['independent_preactivation']
    assert F(r['reference']) == F(r['original_product']) == 1
    assert F(r['modified_product']) == F(3, 4) and F(r['modified_squared_error']) == F(1, 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    report_path = args.directory / 'report.json'
    report = json.loads(report_path.read_text())
    assert report['status'] == 'complete' and report['records'] == 17184
    assert report['experiments']['commit'] == subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    for name, digest in report['source_sha256'].items():
        assert Path(name).name == name and sha256((ROOT / 'scripts' / name).read_bytes()).hexdigest() == digest
    manifest, archive = parent('2026-12-12-deterministic-bias-control')
    assert report['parents'] == {'2026-12-12-deterministic-bias-control': manifest['capsule_sha256']}
    previous = json.loads(archive.read('report.json'))
    assert previous['status'] == 'complete' and json.loads(archive.read('audit.json'))['status'] == 'passed'
    expected = expected_cases(archive, previous)
    audit_witnesses(report['witnesses'])
    path = args.directory / report['statistics']
    assert sha256(path.read_bytes()).hexdigest() == report['statistics_sha256']
    domains, buckets, no_actions, count = Counter(), {}, 0, 0
    with gzip.open(path, 'rt') as stream:
        for index, line in enumerate(stream):
            record = json.loads(line)
            assert record['index'] == index
            key = signature(record)
            assert key in expected
            probability, parent_index, previous_error = expected.pop(key)
            assert F(record['probability']) == probability and record['parent_index'] == parent_index
            assert record['pre_output_bias_squared_error'] is None if previous_error is None else F(record['pre_output_bias_squared_error']) == previous_error
            errors, reference, candidate, corrected, no_action = audit_case(record)
            no_actions += no_action
            domains[record['domain']] += 1
            bucket = buckets.setdefault(key[0] + ':' + key[-1] + ':groups' + str(len(key[-2])), Counter())
            bucket['cases'] += 1
            bucket['probability_sum'] += probability
            bucket['zero_reference'] += reference == 0
            bucket['nonzero_movement'] += candidate != corrected
            bucket['strict_gain'] += errors['joint_projection'] < errors['uncorrected']
            bucket['mean_only_harm'] += errors['mean_only'] > errors['uncorrected']
            bucket['separate_projection_harm'] += errors['separate_projection'] > errors['uncorrected']
            bucket['joint_beats_mean_only'] += errors['joint_projection'] < errors['mean_only']
            bucket['mean_only_beats_joint'] += errors['mean_only'] < errors['joint_projection']
            for name, error in errors.items():
                bucket[name + '_weighted_sum'] += probability * error
            if previous_error is not None:
                bucket['previous_bias_comparable'] += 1
                bucket['joint_beats_previous_bias'] += errors['joint_projection'] < previous_error
                bucket['previous_bias_beats_joint'] += previous_error < errors['joint_projection']
                bucket['previous_bias_weighted_sum'] += probability * previous_error
            count += 1
    assert count == 17184 and not expected and dict(domains) == report['domains']
    assert set(buckets) == set(report['summary'])
    for key, values in buckets.items():
        assert set(values) == set(report['summary'][key])
        assert all(F(report['summary'][key][name]) == value for name, value in values.items())
    audit = dict(status='passed', pointwise_cases=count, both_errors_include_zero_no_action_cases=no_actions,
        all_reference_intervals_gains_and_complete_summaries_checked=True, padding_and_information_witnesses_checked=True,
        report_sha256=sha256(report_path.read_bytes()).hexdigest(),
        scope='Exact finite identity/ReLU pointwise premises only; no native endpoints, neural quality, physical energy or novelty validation')
    (args.directory / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit), flush=True)
    archive.close()


if __name__ == '__main__':
    main()
