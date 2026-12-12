"""Independent uniform-coin audit; no producer or correction-module imports."""

import argparse
from collections import Counter
from fractions import Fraction as F
import gzip
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def domain_keys():
    keys = set()
    groupings = (((0, 1),), ((0,), (1,)))
    for source in product([F(i, 4) for i in range(-3, 4)], repeat=2):
        for u in product((-1, 0, 1), repeat=2):
            for v in product((-1, 0, 1), repeat=2):
                for groups in groupings:
                    keys.add(('quarter_exhaustive', source, u, v, groups))
    receivers = (((1, 0), (1, 0)), ((1, 1), (1, -1)), ((1, -1), (1, -1)))
    for source in product([F(i, 16) for i in range(-12, 13)], repeat=2):
        for u, v in receivers:
            for groups in groupings:
                keys.add(('sixteenth_controls', source, u, v, groups))
    for value in [F(i, 16) for i in range(-12, 13)]:
        for u in (-1, 0, 1):
            for v in (-1, 0, 1):
                keys.add(('scalar_finite_bias', (value,), (u,), (v,), ((0,),)))
    return keys


def linear(weights, values):
    return sum((w * z for w, z in zip(weights, values, strict=True)), F(0))


def enclosure(weights, values, groups):
    center, radius, metadata = F(0), F(0), []
    for group in groups:
        total = sum(weights[i] for i in group)
        deviation = sum(abs(weights[i] - F(total, len(group))) for i in group)
        center += F(total, len(group)) * sum(values[i] for i in group)
        radius += deviation * (max(values[i] for i in group) - min(values[i] for i in group)) / 2
        metadata.append((total, deviation))
    return center, radius, metadata


def audit_case(record):
    x = tuple(map(F, record['source']))
    u, v = tuple(record['u']), tuple(record['v'])
    groups = tuple(tuple(g) for g in record['groups'])
    rounding = record.get('rounding', 'finite_sr')
    assert rounding in ('finite_sr', 'rne')
    denominator = 1 if rounding == 'rne' else 4 ** len(x)
    samples = Counter()
    if rounding == 'rne':
        samples[tuple(round(z) for z in x)] = 1
    else:
        for coins in product(range(4), repeat=len(x)):
            # Compare exact source fractions directly with the four uniform cells.
            q = tuple(math.floor(z) + int(F(coin + 1, 4) <= z - math.floor(z))
                      for z, coin in zip(x, coins, strict=True))
            samples[q] += 1
    assert sum(samples.values()) == denominator
    means = [sum(count * q[i] for q, count in samples.items()) / F(denominator) for i in range(len(x))]
    beta = [mean - value for mean, value in zip(means, x, strict=True)]
    variance = [sum(count * (q[i] - means[i]) ** 2 for q, count in samples.items()) / denominator for i in range(len(x))]
    assert record['floors'] == [math.floor(z) for z in x]
    assert record['probability_numerators'] == [int(4 * (means[i] - math.floor(x[i]))) for i in range(len(x))]
    assert list(map(F, record['beta'])) == beta and list(map(F, record['variance'])) == variance
    assert record['source_centered'] == all(b == 0 for b in beta)
    reference = linear(u, x) * linear(v, x)
    outputs = {q: linear(u, q) * linear(v, q) for q in samples}
    mean = sum((samples[q] * outputs[q] for q in samples), F(0)) / denominator
    bias = mean - reference
    for key, value in (('reference', reference), ('mean', mean), ('bias', bias)):
        assert F(record[key]) == value

    coefficients = tuple(a * b for a, b in zip(u, v, strict=True))
    tc, rc, mc = enclosure(coefficients, variance, groups)
    ux, ur, mu = enclosure(u, x, groups)
    vx, vr, mv = enclosure(v, x, groups)
    ub, ubr, _ = enclosure(u, beta, groups)
    vb, vbr, _ = enclosure(v, beta, groups)
    tf = tc + ux * vb + vx * ub + ub * vb
    rf = rc + abs(ux) * vbr + abs(vb) * ur + ur * vbr
    rf += abs(vx) * ubr + abs(ub) * vr + vr * ubr
    rf += abs(ub) * vbr + abs(vb) * ubr + ubr * vbr
    assert tuple(map(F, record['covariance_interval'])) == (tc, rc)
    assert tuple(map(F, record['full_interval'])) == (tf, rf)
    assert abs(bias - tf) <= rf
    for key, metadata in (('c', mc), ('u', mu), ('v', mv)):
        assert [tuple(map(F, pair)) for pair in record['metadata'][key]] == metadata

    def endpoint(center, radius):
        lower, upper = center - radius, center + radius
        return lower if lower > 0 else upper if upper < 0 else F(0)

    ac, af = endpoint(tc, rc), endpoint(tf, rf)
    assert F(record['covariance_shift']) == ac and F(record['full_shift']) == af

    def mse(shift):
        return sum((samples[q] * (outputs[q] - reference - shift) ** 2 for q in samples), F(0)) / denominator

    nearest = tuple(round(z) for z in x)
    errors = dict(uncorrected=mse(0), rne=(linear(u, nearest) * linear(v, nearest) - reference) ** 2,
        covariance_guard=mse(ac), full_guard=mse(af), unguarded_covariance=mse(tc),
        unguarded_full=mse(tf), exact_bias_oracle=mse(bias),
        independent_branches=sum((n1 * n2 * (linear(u, q1) * linear(v, q2) - reference) ** 2
            for q1, n1 in samples.items() for q2, n2 in samples.items()), F(0)) / denominator ** 2)
    assert {key: F(value) for key, value in record['mse'].items()} == errors
    assert errors['full_guard'] <= errors['uncorrected'] - af ** 2
    if not any(beta):
        assert abs(bias - tc) <= rc
        assert errors['covariance_guard'] <= errors['uncorrected'] - ac ** 2
    output_variance = sum((count * (outputs[q] - mean) ** 2 for q, count in samples.items()), F(0)) / denominator
    assert errors['full_guard'] - (bias - af) ** 2 == output_variance
    assert errors['exact_bias_oracle'] == output_variance
    return (record['domain'], x, u, v, groups), errors, reference, beta, af, denominator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    report_path = args.directory / 'report.json'
    report = json.loads(report_path.read_text())
    assert report['status'] == 'complete' and report['records'] == 11913
    assert report['parameters']['step'] == 1 and report['parameters']['probability_resolution'] == 4
    assert report['experiments']['commit'] == subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    for name, digest in report['source_sha256'].items():
        assert Path(name).name == name and sha256((ROOT / 'scripts' / name).read_bytes()).hexdigest() == digest
    path = args.directory / report['statistics']
    assert sha256(path.read_bytes()).hexdigest() == report['statistics_sha256']
    expected, buckets, domains = domain_keys(), {}, Counter()
    assert len(expected) == 11913
    fixtures, coin_states, index = {}, 0, -1
    with gzip.open(path, 'rt') as stream:
        for index, line in enumerate(stream):
            record = json.loads(line)
            assert record['index'] == index
            key, errors, reference, beta, shift, states = audit_case(record)
            assert key in expected
            expected.remove(key)
            domains[record['domain']] += 1
            coin_states += states
            bucket = buckets.setdefault(key[0] + ':groups' + str(len(key[4])), Counter())
            bucket['cases'] += 1
            bucket['zero_reference'] += reference == 0
            bucket['source_biased'] += any(beta)
            bucket['nonzero_full_shift'] += shift != 0
            bucket['full_strict_gain'] += errors['full_guard'] < errors['uncorrected']
            bucket['full_matches_oracle'] += errors['full_guard'] == errors['exact_bias_oracle']
            for method in ('covariance_guard', 'unguarded_covariance', 'unguarded_full'):
                bucket[method + '_harm'] += errors[method] > errors['uncorrected']
            for method, mse in errors.items():
                bucket[method + '_sum'] += mse
                bucket[method + '_beats_rne'] += mse < errors['rne']
                bucket[method + '_worse_rne'] += mse > errors['rne']
            fixtures[key] = errors
    assert index + 1 == report['records'] and not expected and dict(domains) == report['domains']
    for key, actual in buckets.items():
        recorded = report['summary'][key]
        assert set(actual) == set(recorded)
        assert all(F(recorded[k]) == value for k, value in actual.items())
    first = fixtures[('quarter_exhaustive', (F(0), F(1, 2)), (1, 0), (1, 0), ((0, 1),))]
    assert first['uncorrected'] == first['full_guard'] == 0 and first['unguarded_covariance'] == F(1, 64)
    second = fixtures[('quarter_exhaustive', (F(1, 2), F(1, 2)), (1, 0), (1, 0), ((0, 1),))]
    assert second['uncorrected'] == F(5, 16) and second['full_guard'] == F(1, 4) and second['rne'] == F(1, 16)
    third = fixtures[('scalar_finite_bias', (F(7, 16),), (1,), (1,), ((0,),))]
    assert third['covariance_guard'] - third['uncorrected'] == F(27, 2048)
    audit = dict(status='passed', cases=report['records'], uniform_joint_coin_states=coin_states,
        complete_domains_and_summaries_replayed=True, full_bias_intervals_and_mse_gain_checked=True,
        all_strong_and_harmful_controls_retained=True,
        report_sha256=sha256(report_path.read_bytes()).hexdigest(),
        scope='Exact local bilinear law and arithmetic only; no native FP32 epilogue, neural quality, physical energy or novelty validation')
    (args.directory / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    main()
