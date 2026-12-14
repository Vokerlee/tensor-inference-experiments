"""Independent raw-codebook and enumerated-interval audit; no candidate imports."""

import argparse
import base64
from copy import deepcopy
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import struct

from audit_floating_observations import (
    PARAMETERS, binary, check_fields, direct_error, fresh, grid, rational,
    significant_loss, source,
)
from audit_safe_retargeting import fp8, nearest_word, raw_words

ROOT = Path(__file__).resolve().parents[1]
E4, E5 = 'e4m3fn', 'e5m2'


def data(value):
    return base64.b64decode(value, validate=True)


def serialized(value):
    if isinstance(value, F):
        return [value.numerator, value.denominator]
    if isinstance(value, bytes):
        return base64.b64encode(value).decode()
    if isinstance(value, dict):
        return {key: serialized(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [serialized(item) for item in value]
    return value


@lru_cache(maxsize=20000)
def fields(value, epsilon):
    losses = [significant_loss(value, p) for p in range(1, 9)]
    precision = next(p for p, loss in enumerate(losses, 1) if loss <= epsilon)
    if abs(value) <= epsilon:
        return F(0), precision, None
    numerator = abs(value.numerator)
    fine = (numerator & -numerator).bit_length()-1-(value.denominator.bit_length()-1)
    failure = next(k for k in range(fine+1, fine+10) if grid(value, k) > epsilon)
    step = binary(failure-1)
    quotient = value / step
    lower = quotient.numerator // quotient.denominator
    candidates = (lower*step, (lower+1)*step)
    assert abs(value-candidates[0]) != abs(value-candidates[1])
    witness = min(candidates, key=lambda x: abs(value-x))
    return witness, precision, failure


def check_scalar(row):
    assert len(row) == 12
    m, n, word, y, p, b, lower, upper, difference, shift, coefficient, error = row
    assert type(m) is int and m in range(1, 256, 2) and n in range(m)
    x, epsilon = source(word), F(2*n+1, 2)
    assert x == m
    expected_y, expected_p, expected_b = fields(x, epsilon)
    assert (y, p, b) == (expected_y, expected_p, expected_b)
    assert lower == m-n and upper == m+n and 1 <= lower <= upper <= 509
    assert difference == (lower-1) ^ upper and difference < 512
    assert shift == b-1 and coefficient*2**shift == y and coefficient & 1
    assert error == abs(x-y) <= epsilon
    valuation = lambda z: (z & -z).bit_length()-1
    best = max(valuation(z) for z in range(lower, upper+1))
    winners = [z for z in range(lower, upper+1) if valuation(z) == best]
    assert winners == [y] and best == shift
    assert fields(F(y), F(0))[1:] == (p, b)
    precision_mask = sum(1 << (i-1) for i in range(1, 9) if significant_loss(x, i) <= epsilon)
    grid_mask = sum(1 << k for k in range(10) if grid(x, k) <= epsilon)
    return [m, n, int(expected_y), expected_p, expected_b, precision_mask, grid_mask, int(error)]


def fixture_spec():
    u = binary(-133)
    specs = {}
    for sign, label in ((1, 'pos'), (-1, 'neg')):
        for suffix, x in (('D', F(137, 128)), ('E', F(9, 8))):
            specs[label+'_'+suffix] = ((sign*F(9, 8), sign*x), F(3, 32))
        for suffix, x in (('D', 3*u), ('E', 5*u)):
            specs['range_'+label+'_'+suffix] = ((sign*8*u, sign*x), u)
    specs.update(precision=((F(37, 4), F(1)), F(3, 4)),
        signed_precision=((F(-37, 4), F(1)), F(3, 4)),
        extreme=((255*binary(120), -255*binary(120)), binary(126)),
        zero=((F(0), F(0)), F(1, 16)), ray=((binary(-25), -binary(-25)), binary(-24)),
        refuse=((F(1), F(17, 16)), binary(-26)),
        e4_only=((F(1), F(9, 8)), binary(-26)), e5_only=((F(1), binary(-25)), binary(-26)),
        both=((F(1), F(1, 8)), binary(-26)), tiny=((3*u, -3*u), u),
        included_boundary=((F(4), F(5)), F(1)),
        rational_epsilon=((F(137, 128), F(9, 8)), F(1, 10)))
    return specs


def check_native(rows):
    spec = fixture_spec()
    assert len(rows) == len(spec) == 20 and {r['id'] for r in rows} == set(spec)
    result = {}
    for row in rows:
        name, epsilon = row['id'], rational(row['epsilon'])
        raw = data(row['source_words'])
        assert len(raw) == 256
        ws = [w[0] for w in struct.iter_unpack('<H', raw)]
        xs = tuple(source(w) for w in ws)
        pair, declared_epsilon = spec[name]
        assert epsilon == declared_epsilon and xs == pair*64
        if name == 'zero':
            assert ws == [0, 0x8000]*64
        witnesses = tuple(fields(x, epsilon) for x in xs)
        assert len(row['scalars']) == 128
        for x, recorded, (y, p, b) in zip(xs, row['scalars'], witnesses, strict=True):
            assert rational(recorded['value']) == y and (recorded['precision'], recorded['failure']) == (p, b)
            assert abs(y-x) <= epsilon and fields(y, F(0))[1:] == (p, b)
            m, e, n, lower, upper, difference, shift, coefficient = recorded['trace']
            assert m == 0 if not x else m > 0 and m & 1 and m <= 255
            assert abs(x) == m*binary(e)
            if abs(x) <= epsilon:
                assert [n, lower, upper, difference, shift, coefficient] == [None]*6
            else:
                assert n == epsilon//binary(e) and lower == m-n and upper == m+n
                assert difference == (lower-1)^upper and shift == b-e-1
                assert coefficient*binary(e+shift) == abs(y)
        maximum = max(map(abs, xs))
        eligible = [fmt for fmt in (E5, E4)
                    if direct_error(tuple(sorted(set(xs))), fmt, fresh(xs, fmt)) <= epsilon]
        if name == 'refuse':
            assert not eligible and row['new'] is None and row['old'] is None
            result[name] = dict(source=xs, epsilon=epsilon, new=None, old=None)
            continue
        assert row['new'] is not None and row['old'] is not None
        assert row['new']['header'] == row['old']['header']
        header = row['new']['header']
        assert rational(header['epsilon']) == epsilon and rational(header['maximum']) == maximum
        check_fields(tuple(set(xs)), epsilon, header['failure'], header['required_precision'])
        identity = name.rsplit('_', 1)[0] if name.endswith(('_D', '_E')) else name
        expected_name = E5 if maximum <= epsilon else eligible[0]
        expected_scale = 0 if maximum <= epsilon else header['failure']-1-PARAMETERS[expected_name][1]
        for label in ('new', 'old'):
            state = row[label]
            assert (state['format'], state['scale']) == (expected_name, expected_scale)
            assert (state['source_id'], state['epoch']) == ('source:'+identity, 3)
            table = raw_words(expected_name)
            expected = (bytes(table[y/binary(expected_scale)] for y, _, _ in witnesses)
                        if label == 'new' else
                        bytes(128) if maximum <= epsilon else
                        bytes(nearest_word(x, expected_name, expected_scale) for x in xs))
            assert data(state['payload']) == expected
        result[name] = dict(source=xs, epsilon=epsilon,
            new=tuple(y for y, _, _ in witnesses),
            old=tuple(fp8(w, expected_name)*binary(expected_scale) for w in data(row['old']['payload'])))
    return result


def expected_profiles(native):
    result = {}
    selections = dict(all=range(128), odd=range(1, 128, 2), even=range(0, 128, 2),
                      dup=(1, 1, 0, 127), mixed=(127, 0, 65, 2))
    for name in native:
        if native[name]['new'] is None:
            continue
        for label, indices in selections.items():
            result[name+':'+label] = ([name], [[0, i] for i in indices])
    result['cross_D'] = (['pos_D', 'neg_D'], [[0, 1], [1, 1], [0, 65], [1, 127]])
    assert len(result) == 96
    return result


def check_views(rows, native, *, stream=None):
    profiles = expected_profiles(native)
    assert len(rows) == 96 and {r['id'] for r in rows} == set(profiles)
    queries = new_count = old_count = 0
    for row in rows:
        names, coordinates = profiles[row['id']]
        assert (row['parents'], row['coordinates']) == (names, coordinates)
        epsilon = native[names[0]]['epsilon']
        assert rational(row['epsilon']) == epsilon
        parents = tuple(x for name in names for x in native[name]['source'])
        maximum = max(map(abs, parents))
        xs = tuple(native[names[g]]['source'][i] for g, i in coordinates)
        observations = {}
        values = {label: tuple(native[names[g]][label][i] for g, i in coordinates)
                  for label in ('new', 'old')}
        for label, reference, tolerance in [('new', xs, epsilon), ('old', values['old'], F(0))]:
            local = [fields(x, tolerance) for x in set(reference)]
            b = min((b for _, _, b in local if b is not None), default=None)
            p = max(p for _, p, _ in local)
            observed = row['observation' if label == 'new' else 'old_observation']
            assert observed['failure'] == b and observed['required_precision'] == p
            assert rational(observed['epsilon']) == epsilon and rational(observed['maximum']) == maximum
            observations[label] = (p, b)
        options = set()
        for fmt in (E4, E5):
            lower = fresh(parents, fmt)
            scales = {lower-1, lower, lower+1, 0}
            if observations['new'][1] is not None:
                upper = observations['new'][1]-1-PARAMETERS[fmt][1]
                scales.update((upper, upper+1))
            options.update((fmt, a) for a in scales)
        if row['id'].startswith('range_') and row['id'].endswith(':odd'):
            options.add((E4, -140))
        assert [(q['format'], q['scale']) for q in row['queries']] == sorted(options)
        answers = []
        for query in row['queries']:
            fmt, a = query['format'], query['scale']
            bound, step = PARAMETERS[fmt][2]*binary(a), binary(a)
            source_safe = maximum <= bound and direct_error(tuple(sorted(set(xs))), fmt, a) <= epsilon
            answer = dict(format=fmt, scale=a)
            for label in ('new', 'old'):
                target = tuple(max(-bound, min(bound, y)) for y in values[label])
                table = raw_words(fmt)
                representable = maximum <= bound and all(y/step in table for y in target)
                if label == 'new':
                    assert representable == source_safe
                recorded = query[label]
                assert recorded['accepted'] == representable
                answer[label] = dict(accepted=representable)
                if representable:
                    payload = bytes(table[y/step] for y in target)
                    errors = tuple(abs(y-x) for y, x in zip(target, xs, strict=True))
                    assert data(recorded['payload']) == payload
                    assert tuple(map(rational, recorded['errors'])) == errors and max(errors) <= epsilon
                    answer[label].update(payload=payload, errors=errors)
            assert not query['old']['accepted'] or query['new']['accepted']
            new_count += query['new']['accepted'];old_count += query['old']['accepted'];queries += 1
            answers.append(answer)
        if stream is not None:
            stream.write(json.dumps(serialized(dict(id=row['id'], queries=answers)), separators=(',', ':'))+'\n')
            stream.flush()
    return dict(profiles=96, queries=queries, new_admissions=new_count, old_admissions=old_count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    directory = parser.parse_args().directory
    scalars = [json.loads(line) for line in (directory/'scalars.jsonl').read_text().splitlines()]
    assert len(scalars) == 16384 and [(r[0], r[1]) for r in scalars] == [
        (m, n) for m in range(1, 256, 2) for n in range(m)]
    with (directory/'scalar-oracle.jsonl').open('w') as stream:
        for row in scalars:
            stream.write(json.dumps(check_scalar(row), separators=(',', ':'))+'\n');stream.flush()
    native_rows = json.loads((directory/'native.json').read_text())
    native = check_native(native_rows)
    views = [json.loads(line) for line in (directory/'views.jsonl').read_text().splitlines()]
    with (directory/'view-oracle.jsonl').open('w') as stream:
        result = check_views(views, native, stream=stream)
    controls = json.loads((directory/'controls.json').read_text())
    lookup = {r['id']: r for r in native_rows}
    for sign in ('pos', 'neg'):
        assert controls[sign+'_old_collision_new_distinct'] is True
        assert lookup[sign+'_D']['old'] == lookup[sign+'_E']['old']
        assert lookup[sign+'_D']['new'] != lookup[sign+'_E']['new']
        assert controls['range_'+sign] == dict(same_new_state=True, source_safe=[True, False])
        assert lookup['range_'+sign+'_D']['new'] == lookup['range_'+sign+'_E']['new']
        for suffix in ('D', 'E'):
            r = next(r for r in views if r['id'] == 'range_'+sign+'_'+suffix+':odd')
            q = next(q for q in r['queries'] if q['format'] == E4 and q['scale'] == -140)
            assert not q['new']['accepted'] and not q['old']['accepted']
    report = json.loads((directory/'report.json').read_text())
    assert (report['scalar_rows'], report['native_fixtures'], report['encoded_parents'],
            report['initial_refusals'], report['view_profiles']) == (16384, 20, 19, 1, 96)
    for name, digest in report['source_files'].items():
        assert sha256((ROOT/name).read_bytes()).hexdigest() == digest
    rejected = []
    for label in ('scalar_value', 'scalar_precision', 'scalar_failure', 'parent_payload', 'missing_view', 'target_output'):
        try:
            if label.startswith('scalar_'):
                row = list(scalars[0]);row[{'scalar_value': 3, 'scalar_precision': 4, 'scalar_failure': 5}[label]] += 1
                check_scalar(row)
            elif label == 'parent_payload':
                rows = deepcopy(native_rows);payload = bytearray(data(rows[0]['new']['payload']));payload[0] ^= 1
                rows[0]['new']['payload'] = base64.b64encode(payload).decode();check_native(rows)
            elif label == 'missing_view':
                check_views(views[:-1], native)
            else:
                rows = deepcopy(views)
                query = next(q for row in rows for q in row['queries'] if q['new']['accepted'])
                payload = bytearray(data(query['new']['payload']));payload[0] ^= 1
                query['new']['payload'] = base64.b64encode(payload).decode();check_views(rows, native)
        except (AssertionError, KeyError, ValueError):
            rejected.append(label)
        else:
            raise AssertionError('undetected evidence corruption: '+label)
    audit = dict(status='passed', scalar_rows=16384, native_fixtures=20,
        encoded_parents=19, initial_refusals=1, **result, corruptions_rejected=rejected,
        mathematical_proofs_machine_checked=False, native_device_or_task_quality_tested=False)
    (directory/'audit.json').write_text(json.dumps(audit, separators=(',', ':'))+'\n')
    print(json.dumps(audit))


if __name__ == '__main__':
    main()
