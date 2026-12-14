"""Independent finite-codebook audit; imports neither new candidate nor producer."""

import argparse
import base64
from bisect import bisect_left
from copy import deepcopy
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import zipfile

from audit_floating_observations import (
    PARAMETERS, binary, ceiling, codebook, direct_error, fresh, rational, source,
)
from audit_safe_retargeting import fp8, raw_words
from audit_scalar_witnesses import fields

ROOT = Path(__file__).resolve().parents[1]
SEED = 'reports/statistics/2026-12-14-scalar-witnesses/evidence.zip'
SEED_SHA = 'e050f80f3e9bf688ad1ad93cd56c39e67029a9264ebe4c03bfa261008cdd3740'


def data(s):
    return base64.b64decode(s, validate=True)


@lru_cache(maxsize=4)
def coded(name):
    if name.startswith('symmetric_int'):
        return {x: int(x) & 255 for x in codebook(name)}
    return raw_words(name)


def decode(w, name):
    if name.startswith('symmetric_int'):
        x = F(w if w < 128 else w - 256)
        assert x in codebook(name)
        return x
    return fp8(w, name)


def menu(t, b, name):
    c = ceiling(t / PARAMETERS[name][2]) if t > 0 else 0
    result = {0, c - 1, c, c + 1}
    if b is not None:
        u = b - 1 - PARAMETERS[name][1]
        result.update((u - 1, u, u + 1))
    return sorted(result)


def power_index(y):
    numerator = abs(y.numerator)
    assert y and numerator & (numerator - 1) == 0
    h = numerator.bit_length() - y.denominator.bit_length()
    assert -133 <= h <= 128
    return 2 ** (h + 133) if h < -126 else (h + 127) * 128


def power_flag(y):
    n = abs(y.numerator)
    return bool(n) and not n & (n - 1)


def check_canonical(record, seed):
    m, n, word, y, _, b = seed[:6]
    assert record[:2] == [m, n] and len(record) == 5
    epsilon, y = F(2 * n + 1, 2), F(y)
    delta, recovered = record[2], None
    if power_flag(y):
        expected = (word & 0x7fff) - power_index(y)
        assert type(delta) is int and delta == expected and -128 <= delta <= 64
        recovered = power_index(y) + delta
        assert recovered == word and source(recovered) == m
    else:
        assert delta is None
    truth, membership = [], []
    for name in PARAMETERS:
        scales = menu(max(F(0), m - epsilon), b, name)
        truth.append(sum(int(direct_error((F(m),), name, a) <= epsilon) << j
                         for j, a in enumerate(scales)))
        membership.append(sum(int(y / binary(a) in coded(name)) << j
                              for j, a in enumerate(scales)))
    assert record[3:] == [truth, membership]
    if not power_flag(y):
        assert truth == membership
    return [m, n, truth, not power_flag(y), recovered]


def exact_state(xs, epsilon, identity, epoch):
    for name in ('e5m2', 'e4m3fn'):
        scale = fresh(xs, name)
        table, step = coded(name), binary(scale)
        if all(x / step in table for x in xs):
            return dict(source_id=identity, epoch=epoch, epsilon=[epsilon.numerator, epsilon.denominator],
                        format=name, scale=scale,
                        payload=base64.b64encode(bytes(table[x / step] for x in xs)).decode())
    return None


def check_native(rows, seed):
    source_rows = {r['id']: r for r in seed}
    assert len(rows) == 22 and [r['id'] for r in rows] == list(source_rows) + ['pos_G', 'neg_G']
    result = {}
    for row in rows:
        name = row['id']
        fresh_case = name.endswith('_G')
        if fresh_case:
            original = deepcopy(source_rows[name[:-1] + 'D'])
            ws = list(struct.unpack('<128H', data(original['source_words'])))
            ws[1] = 0xbf70 if name.startswith('neg') else 0x3f70
            assert data(row['source_words']) == struct.pack('<128H', *ws)
            assert row['seed_id'] is None
            original['new'], original['old'] = row['new'], row['old']
        else:
            original = source_rows[name]
            assert row['seed_id'] == name
            ws = list(struct.unpack('<128H', data(original['source_words'])))
        xs = tuple(source(w) for w in ws)
        epsilon = rational(original['epsilon'])
        if name == 'refuse':
            assert row['cache'] is None and row['exact'] is None
            result[name] = dict(source=xs, words=ws, cache=None, original=original)
            continue
        cache, old_new = row['cache'], original['new']
        assert set(cache) == {'source_id', 'epoch', 'epsilon', 'format', 'scale', 'payload', 'exceptions'}
        assert all(cache[k] == old_new[k] for k in ('source_id', 'epoch', 'format', 'scale', 'payload'))
        assert rational(cache['epsilon']) == epsilon
        ys = tuple(fp8(w, cache['format']) * binary(cache['scale']) for w in data(cache['payload']))
        assert len(ys) == 128
        expected_y = tuple(fields(x, epsilon)[0] for x in xs)
        assert ys == expected_y
        exceptions = []
        for w, y in zip(ws, ys, strict=True):
            if power_flag(y):
                delta = (w & 0x7fff) - power_index(y)
                assert -128 <= delta <= 64 and (source(w) < 0) == (y < 0)
                recovered = power_index(y) + delta | (0x8000 if y < 0 else 0)
                assert recovered == w
                exceptions.append(delta & 255)
        assert data(cache['exceptions']) == bytes(exceptions)
        assert row['exact'] == exact_state(xs, epsilon, cache['source_id'], cache['epoch'])
        if fresh_case:
            header = old_new['header']
            assert header == original['old']['header']
            assert rational(header['maximum']) == max(map(abs, xs))
            assert header['required_precision'] == max(fields(x, epsilon)[1] for x in set(xs))
            assert header['failure'] == min(fields(x, epsilon)[2] for x in set(xs))
            assert data(old_new['payload']) == data(source_rows[name[:-1] + 'D']['new']['payload'])
        result[name] = dict(source=xs, words=ws, cache=cache, epsilon=epsilon,
                            values=ys, exact=row['exact'], original=original)
    assert sum(r['cache'] is not None for r in result.values()) == 21
    return result


def expected_profiles(seed):
    result = {r['id']: (r['parents'], r['coordinates']) for r in seed}
    selections = dict(all=range(128), odd=range(1, 128, 2), even=range(0, 128, 2),
                      dup=(1, 1, 0, 127), mixed=(127, 0, 65, 2))
    for name in ('pos_G', 'neg_G'):
        for label, indices in selections.items():
            result[name + ':' + label] = ([name], [[0, i] for i in indices])
    for name in ('pos_D', 'neg_D', 'pos_G', 'neg_G'):
        result[name + ':singleton'] = ([name], [[0, 1]])
    assert len(result) == 110
    return result


def expected_trace(groups, coordinates, ys, name, scale, epsilon):
    p, g, maximum = PARAMETERS[name]
    bound, step = maximum * binary(scale), binary(scale)
    required = [fields(y, F(0))[1:] for y in set(ys)]
    if any(lp > p or b is not None and scale + g >= b for lp, b in required):
        return False, 'precision_grid', 0, 0
    if any(abs(y) > bound and not power_flag(y) for y in ys):
        return False, 'nonpower_range', 0, 0
    seen, reads, scans = set(), 0, 0
    for coordinate, y in zip(coordinates, ys, strict=True):
        if abs(y) <= bound:
            continue
        parent, index = coordinate
        if tuple(coordinate) not in seen:
            seen.add(tuple(coordinate))
            reads += 1
            scans += index
        if abs(groups[parent]['source'][index]) - epsilon > bound:
            return False, 'power_range', reads, scans
    return True, None, reads, scans


def nearest_code(x, name, scale):
    ordered, normalized, table = codebook(name), x / binary(scale), coded(name)
    j = bisect_left(ordered, normalized)
    options = ordered[max(0, j - 1):min(len(ordered), j + 1)]
    return table[min(options, key=lambda y: (abs(y - normalized), table[y] & 1, table[y]))]


def check_output(record, accepted, payload, xs, name, scale, epsilon, pool, used):
    assert record['accepted'] is accepted
    if not accepted:
        assert 'payload' not in record and 'error_id' not in record
        return
    assert data(record['payload']) == payload
    identifier = record['error_id']
    assert type(identifier) is int and 0 <= identifier < len(pool)
    used.add(identifier)
    actual_errors = tuple(abs(decode(w, name) * binary(scale) - x)
                          for w, x in zip(payload, xs, strict=True))
    assert tuple(map(rational, pool[identifier])) == actual_errors
    assert max(actual_errors) <= epsilon


def check_views(rows, native, seed, pool, stream=None):
    profiles = expected_profiles(seed)
    assert len(rows) == 110 and [r['id'] for r in rows] == list(profiles)
    totals = dict(profiles=110, queries=0, full=0, membership=0, witness_parent=0,
                  old_rne_parent=0, lossless=0, lossless_available_queries=0,
                  exception_reads=0, prefix_inspections=0, zero_read_queries=0)
    used = set()
    for row in rows:
        names, coordinates = profiles[row['id']]
        assert row['parents'] == names and row['coordinates'] == coordinates
        groups = [native[n] for n in names]
        epsilon = groups[0]['epsilon']
        assert rational(row['epsilon']) == epsilon and all(g['epsilon'] == epsilon for g in groups)
        xs = tuple(groups[g]['source'][i] for g, i in coordinates)
        ys = tuple(groups[g]['values'][i] for g, i in coordinates)
        maximum = max(abs(x) for g in groups for x in g['source'])
        b = min((fields(x, epsilon)[2] for x in set(xs) if abs(x) > epsilon), default=None)
        t = max(F(0), max(map(abs, xs)) - epsilon)
        options = [(name, a) for name in PARAMETERS for a in menu(t, b, name)]
        assert [(q['format'], q['scale']) for q in row['queries']] == options
        oracle = []
        for record, (name, scale) in zip(row['queries'], options, strict=True):
            step, table = binary(scale), coded(name)
            bound = PARAMETERS[name][2] * step
            truth = direct_error(tuple(sorted(set(xs))), name, scale) <= epsilon
            accepted, reason, reads, scans = expected_trace(groups, coordinates, ys, name, scale, epsilon)
            assert accepted is truth
            full = record['full']
            assert full['exception_reads'] == reads and full['prefix_inspections'] == scans
            if not truth:
                assert full['reason'] == reason
            targets = tuple(max(-bound, min(bound, y)) for y in ys)
            expected = bytes(table[y / step] for y in targets) if truth else None
            check_output(full, truth, expected, xs, name, scale, epsilon, pool, used)
            membership = all(y / step in table for y in ys)
            assert not membership or truth
            check_output(record['membership'], membership,
                         bytes(table[y / step] for y in ys) if membership else None,
                         xs, name, scale, epsilon, pool, used)
            decisions = dict(full=truth, membership=membership)
            for label, old_label in (('witness_parent', 'new'), ('old_rne_parent', 'old')):
                selected = tuple(fp8(data(groups[g]['original'][old_label]['payload'])[i],
                                     groups[g]['original'][old_label]['format'])
                                 * binary(groups[g]['original'][old_label]['scale'])
                                 for g, i in coordinates)
                clipped = tuple(max(-bound, min(bound, y)) / step for y in selected)
                ok = maximum <= bound and all(y in table for y in clipped)
                assert not ok or truth
                check_output(record[label], ok, bytes(table[y] for y in clipped) if ok else None,
                             xs, name, scale, epsilon, pool, used)
                decisions[label] = ok
            available = all(g['exact'] is not None for g in groups)
            if available:
                totals['lossless_available_queries'] += 1
                check_output(record['lossless'], truth,
                             bytes(nearest_code(x, name, scale) for x in xs) if truth else None,
                             xs, name, scale, epsilon, pool, used)
                decisions['lossless'] = truth
            else:
                assert record['lossless'] is None
                decisions['lossless'] = False
            for key, decision in decisions.items():
                totals[key] += decision
            totals['queries'] += 1
            totals['exception_reads'] += reads
            totals['prefix_inspections'] += scans
            totals['zero_read_queries'] += not reads
            oracle.append([name, scale, truth, reads, scans])
        if stream is not None:
            stream.write(json.dumps(dict(id=row['id'], queries=oracle), separators=(',', ':')) + '\n')
            stream.flush()
    assert used == set(range(len(pool)))
    canonical_vectors = [tuple(map(rational, vector)) for vector in pool]
    assert len(set(canonical_vectors)) == len(pool)
    return totals


def check_controls(controls, rows, native):
    for sign in ('pos', 'neg'):
        assert controls[sign + '_D_G'] == dict(same_payload=True, different_exceptions=True,
                                              both_lossless_unavailable=True)
        assert controls['range_' + sign] == dict(same_payload=True, different_exceptions=True)
        for names, suffix, fmt, scale in (((sign + '_D', sign + '_G'), ':singleton', 'e5m2', -16),
                (('range_' + sign + '_D', 'range_' + sign + '_E'), ':odd', 'e4m3fn', -140)):
            outcomes = []
            for n in names:
                row = next(r for r in rows if r['id'] == n + suffix)
                q = next(q for q in row['queries'] if (q['format'], q['scale']) == (fmt, scale))
                outcomes.append(q['full']['accepted'])
                assert not q['membership']['accepted'] and not q['witness_parent']['accepted']
            assert outcomes == ([False, True] if suffix == ':singleton' else [True, False])
            a, b = map(native.__getitem__, names)
            assert a['cache']['payload'] == b['cache']['payload']
            assert a['cache']['exceptions'] != b['cache']['exceptions']
            if suffix == ':singleton':
                assert a['exact'] is None and b['exact'] is None
    excluded = controls['excluded_endpoint']
    assert rational(excluded['source']) == F(11, 4) and rational(excluded['epsilon']) == F(1, 4)
    assert rational(excluded['witness']) == 3 and rational(excluded['endpoint']) == F(5, 2)
    target = list(map(rational, excluded['target']))
    assert target == [F(n, 2) for n in range(-5, 6)]
    assert min(abs(F(11, 4) - y) for y in target) == rational(excluded['direct_distance']) == F(1, 4)
    assert 3 not in target and excluded['membership'] is False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    directory = parser.parse_args().directory
    raw_seed = (ROOT / SEED).read_bytes()
    assert sha256(raw_seed).hexdigest() == SEED_SHA
    with zipfile.ZipFile(io.BytesIO(raw_seed)) as archive:
        seed_scalars = [json.loads(line) for line in archive.read('scalars.jsonl').splitlines()]
        seed_native = json.loads(archive.read('native.json'))
        seed_views = [json.loads(line) for line in archive.read('views.jsonl').splitlines()]
    canonical = [json.loads(line) for line in (directory / 'canonical.jsonl').read_text().splitlines()]
    assert len(canonical) == len(seed_scalars) == 16384
    with (directory / 'canonical-oracle.jsonl').open('w') as stream:
        for record, seed in zip(canonical, seed_scalars, strict=True):
            stream.write(json.dumps(check_canonical(record, seed), separators=(',', ':')) + '\n')
    native_rows = json.loads((directory / 'native.json').read_text())
    native = check_native(native_rows, seed_native)
    rows = [json.loads(line) for line in (directory / 'views.jsonl').read_text().splitlines()]
    pool = json.loads((directory / 'errors.json').read_text())
    with (directory / 'view-oracle.jsonl').open('w') as stream:
        result = check_views(rows, native, seed_views, pool, stream)
    check_controls(json.loads((directory / 'controls.json').read_text()), rows, native)
    report = json.loads((directory / 'report.json').read_text())
    assert (report['scalar_rows'], report['native_fixtures'], report['encoded_parents'],
            report['initial_refusals'], report['error_vectors']) == (16384, 22, 21, 1, len(pool))
    assert report['seed_sha256'] == SEED_SHA
    assert all(report[k] == v for k, v in result.items())
    assert report['metadata_index_and_codec_cost_included'] is False and report['hardware_or_task_claim'] is False
    for name, digest in report['source_files'].items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == digest
    for name, sizes in report['cache_payloads'].items():
        assert sizes == dict(native_bytes=len(data(native[name]['cache']['payload'])),
                             exception_bytes=len(data(native[name]['cache']['exceptions'])))
    rejected = []
    for label in ('canonical_mask', 'exception_byte', 'missing_view', 'target_payload', 'error_vector', 'read_trace'):
        try:
            if label == 'canonical_mask':
                bad = deepcopy(canonical[0])
                bad[3][0] ^= 1
                check_canonical(bad, seed_scalars[0])
            elif label == 'exception_byte':
                bad = deepcopy(native_rows)
                bs = bytearray(data(bad[0]['cache']['exceptions']))
                bs[0] ^= 1
                bad[0]['cache']['exceptions'] = base64.b64encode(bs).decode()
                check_native(bad, seed_native)
            elif label == 'missing_view':
                check_views(rows[:-1], native, seed_views, pool)
            else:
                bad, bad_pool = deepcopy(rows), deepcopy(pool)
                q = next(q for r in bad for q in r['queries'] if q['full']['accepted'])
                if label == 'target_payload':
                    bs = bytearray(data(q['full']['payload']))
                    bs[0] ^= 1
                    q['full']['payload'] = base64.b64encode(bs).decode()
                elif label == 'error_vector':
                    error = bad_pool[q['full']['error_id']][0]
                    error[0] += error[1]
                else:
                    q['full']['exception_reads'] += 1
                check_views(bad, native, seed_views, bad_pool)
        except (AssertionError, KeyError, ValueError):
            rejected.append(label)
        else:
            raise AssertionError('undetected evidence corruption: ' + label)
    audit = dict(status='passed', scalar_rows=16384, native_fixtures=22, encoded_parents=21,
                 initial_refusals=1, **result, error_vectors=len(pool), corruptions_rejected=rejected,
                 mathematical_proofs_machine_checked=False, hardware_or_task_claim=False)
    (directory / 'audit.json').write_text(json.dumps(audit, separators=(',', ':')) + '\n')
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    main()
