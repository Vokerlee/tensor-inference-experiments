"""Preserve new finite predicates and native queries from immutable seed bytes."""

import argparse
import base64
from dataclasses import asdict
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import subprocess
import zipfile

from finite_native_cache import (
    PARAMETERS, admissible, exact_prepare, exact_query, point, prepare,
    profile, query, value, words,
)
from floating_observations import FixedObservation, ceil_log, power
from safe_retargeting import Refused, StoredGroup, decode, encode as old_encode
from scalar_witnesses import encode, _structure

ROOT = Path(__file__).resolve().parents[1]
SEED = 'reports/statistics/2026-12-14-scalar-witnesses/evidence.zip'
SEED_SHA = 'e050f80f3e9bf688ad1ad93cd56c39e67029a9264ebe4c03bfa261008cdd3740'
MEMBERS = {
    'scalars.jsonl': '66144c4dddc6da241ecc6b7a33d89411f5c7111992f88a04a4d2d53730bc1a39',
    'native.json': 'de945d2817cbca216e42a9ecb4e0729451c3f2484fee8e38bfba0c256cc70b5d',
    'views.jsonl': '799819ba2e027aa67b09393503142690aa96667d9795167783da429c2153a4db',
}
FILES = [
    'scripts/finite_native_cache.py', 'scripts/probe_finite_native_cache.py',
    'scripts/audit_finite_native_cache.py', 'tests/test_finite_native_cache.py',
    '.github/workflows/finite-native-cache.yml', 'scripts/scalar_witnesses.py',
    'scripts/safe_retargeting.py', 'scripts/floating_observations.py',
    'scripts/audit_floating_observations.py', 'scripts/audit_safe_retargeting.py',
    'scripts/audit_scalar_witnesses.py', 'scripts/research_log_capsule.py', SEED,
]


def encoded(x):
    if isinstance(x, F):
        return [x.numerator, x.denominator]
    if isinstance(x, bytes):
        return base64.b64encode(x).decode()
    if isinstance(x, dict):
        return {k: encoded(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [encoded(v) for v in x]
    return x


def dump(path, obj):
    path.write_text(json.dumps(encoded(obj), separators=(',', ':')) + '\n')


def load_seed():
    raw = (ROOT / SEED).read_bytes()
    assert sha256(raw).hexdigest() == SEED_SHA
    result = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for name, digest in MEMBERS.items():
            data = archive.read(name)
            assert sha256(data).hexdigest() == digest
            result[name] = (json.loads(data) if name.endswith('.json') else
                            [json.loads(line) for line in data.splitlines()])
    return result


def group(record):
    h = record['header']
    header = FixedObservation(F(*h['epsilon']), F(*h['maximum']),
                              h['failure'], h['required_precision'])
    return StoredGroup(record['source_id'], record['epoch'], header,
                       record['format'], record['scale'], base64.b64decode(record['payload']))


def menu(effective_maximum, failure, name):
    _, g, maximum = PARAMETERS[name]
    c = ceil_log(effective_maximum / maximum) if effective_maximum > 0 else 0
    scales = {c - 1, c, c + 1, 0}
    if failure is not None:
        u = failure - 1 - g
        scales.update((u - 1, u, u + 1))
    return sorted(scales)


def native(seed):
    records, states, originals, old = [], {}, {}, {}
    for row in seed['native.json']:
        name = row['id']
        ws = tuple(w[0] for w in struct.iter_unpack('<H', base64.b64decode(row['source_words'])))
        originals[name] = ws
        if row['new'] is None:
            records.append(dict(id=name, seed_id=name, cache=None, exact=None))
            continue
        state = prepare(group(row['new']), ws)
        exact = exact_prepare(ws, state.epsilon, source_id=state.source_id, epoch=state.epoch)
        states[name], old[name] = state, group(row['old'])
        records.append(dict(id=name, seed_id=name, cache=asdict(state),
                            exact=None if exact is None else asdict(exact)))
    for sign, label in ((1, 'pos'), (-1, 'neg')):
        name, parent = label + '_G', label + '_D'
        ws = list(originals[parent])
        ws[1] = 0x3f70 | (0x8000 if sign < 0 else 0)
        ws = tuple(ws)
        epsilon, identity = F(3, 32), states[parent].source_id
        new = encode(ws, epsilon, source_id=identity, epoch=3)
        old_group = old_encode(tuple(map_source(ws)), epsilon, source_id=identity, epoch=3)
        state = prepare(new, ws)
        exact = exact_prepare(ws, epsilon, source_id=identity, epoch=3)
        states[name], old[name], originals[name] = state, old_group, ws
        records.append(dict(id=name, seed_id=None, source_words=struct.pack('<128H', *ws),
                            new=asdict(new), old=asdict(old_group), cache=asdict(state),
                            exact=None if exact is None else asdict(exact)))
    return records, states, originals, old


def map_source(ws):
    from finite_native_cache import source_value
    return tuple(source_value(w) for w in ws)


def canonical(seed, output):
    count = 0
    with (output / 'canonical.jsonl').open('w') as stream:
        for row in seed['scalars.jsonl']:
            m, n, word, y, _, b = row[:6]
            epsilon = F(2 * n + 1, 2)
            item = point(F(y), word)
            full, membership = [], []
            fields = profile((item,), epsilon)
            for name in PARAMETERS:
                target = words(name)
                scales = menu(max(F(0), m - epsilon), b, name)
                full.append(sum(int(admissible(fields, name, a)) << j for j, a in enumerate(scales)))
                membership.append(sum(int(F(y) / power(a) in target) << j
                                      for j, a in enumerate(scales)))
            stream.write(json.dumps([m, n, item.delta, full, membership], separators=(',', ':')) + '\n')
            count += 1
    return count


class ErrorPool:
    def __init__(self):
        self.vectors = []
        self.ids = {}

    def intern(self, vector):
        vector = tuple(vector)
        if vector not in self.ids:
            self.ids[vector] = len(self.vectors)
            self.vectors.append(vector)
        return self.ids[vector]


def guard_output(groups, coordinates, name, scale, maximum):
    bound, step, table = PARAMETERS[name][2] * power(scale), power(scale), words(name)
    if maximum > bound:
        raise Refused('original parent range')
    ys = [decode(groups[g].payload[i], groups[g].format) * power(groups[g].scale)
          for g, i in coordinates]
    clipped = [max(-bound, min(bound, y)) / step for y in ys]
    if not all(y in table for y in clipped):
        raise Refused('postclip target membership')
    return bytes(table[y] for y in clipped)


def profiles(seed):
    result = [(r['id'], r['parents'], r['coordinates']) for r in seed['views.jsonl']]
    selections = dict(all=range(128), odd=range(1, 128, 2), even=range(0, 128, 2),
                      dup=(1, 1, 0, 127), mixed=(127, 0, 65, 2))
    for prefix in ('pos', 'neg'):
        for label, indices in selections.items():
            result.append((prefix + '_G:' + label, [prefix + '_G'], [[0, i] for i in indices]))
    for name in ('pos_D', 'neg_D', 'pos_G', 'neg_G'):
        result.append((name + ':singleton', [name], [[0, 1]]))
    assert len(result) == 110
    return result


def views(seed, states, originals, old, native_rows):
    pool, totals = ErrorPool(), dict(profiles=0, queries=0, full=0, membership=0,
                                    witness_parent=0, old_rne_parent=0, lossless=0,
                                    lossless_available_queries=0, exception_reads=0,
                                    prefix_inspections=0, zero_read_queries=0)
    from finite_native_cache import ExactCache
    exacts = {r['id']: None if r['exact'] is None else ExactCache(
        **{**r['exact'], 'epsilon': F(*r['exact']['epsilon']),
           'payload': base64.b64decode(r['exact']['payload'])}) for r in encoded(native_rows)}
    for label, names, coordinates in profiles(seed):
        coordinates = tuple(map(tuple, coordinates))
        groups = tuple(states[name] for name in names)
        old_groups = tuple(old[name] for name in names)
        epsilon = groups[0].epsilon
        xs = tuple(map_source((originals[names[g]][i] for g, i in coordinates)))
        selected = tuple(decode(groups[g].payload[i], groups[g].format) * power(groups[g].scale)
                         for g, i in coordinates)
        failures = [_structure(y)[1] for y in selected if y]
        b = min(failures, default=None)
        t = max(F(0), max(map(abs, xs)) - epsilon)
        maximum = max(abs(x) for name in names for x in map_source(originals[name]))
        bindings = tuple((g.source_id, g.epoch) for g in groups)
        answers = []
        for name in PARAMETERS:
            for a in menu(t, b, name):
                target, step = words(name), power(a)
                answer = dict(format=name, scale=a)
                try:
                    result = query(groups, coordinates, name, a, epsilon=epsilon,
                                   expected_bindings=bindings)
                    full = dict(accepted=True, payload=result.payload,
                                exception_reads=result.exception_reads,
                                prefix_inspections=result.prefix_inspections)
                except Refused as exc:
                    full = dict(accepted=False, reason=str(exc),
                                exception_reads=getattr(exc, 'exception_reads', 0),
                                prefix_inspections=getattr(exc, 'prefix_inspections', 0))
                answer['full'] = full
                if all(y / step in target for y in selected):
                    answer['membership'] = dict(accepted=True,
                        payload=bytes(target[y / step] for y in selected))
                else:
                    answer['membership'] = dict(accepted=False)
                for key, parents in (('witness_parent', groups), ('old_rne_parent', old_groups)):
                    try:
                        payload = guard_output(parents, coordinates, name, a, maximum)
                        answer[key] = dict(accepted=True, payload=payload)
                    except Refused:
                        answer[key] = dict(accepted=False)
                if all(exacts[parent] is not None for parent in names):
                    totals['lossless_available_queries'] += 1
                    try:
                        result = exact_query(tuple(exacts[parent] for parent in names), coordinates,
                                             name, a, epsilon=epsilon, expected_bindings=bindings)
                        answer['lossless'] = dict(accepted=True, payload=result.payload)
                    except Refused:
                        answer['lossless'] = dict(accepted=False)
                else:
                    answer['lossless'] = None
                for key in ('full', 'membership', 'witness_parent', 'old_rne_parent', 'lossless'):
                    record = answer[key]
                    if record is not None and record['accepted']:
                        ys = tuple(value(w, name) * step for w in record['payload'])
                        errors = tuple(abs(y - x) for y, x in zip(ys, xs, strict=True))
                        assert max(errors) <= epsilon
                        record['error_id'] = pool.intern(errors)
                        totals[key] += 1
                totals['queries'] += 1
                totals['exception_reads'] += full['exception_reads']
                totals['prefix_inspections'] += full['prefix_inspections']
                totals['zero_read_queries'] += not full['exception_reads']
                answers.append(answer)
        totals['profiles'] += 1
        yield dict(id=label, parents=names, coordinates=coordinates, epsilon=epsilon,
                   queries=answers), pool, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    seed = load_seed()
    count = canonical(seed, output)
    rows, states, originals, old = native(seed)
    dump(output / 'native.json', rows)
    with (output / 'views.jsonl').open('w') as stream:
        for record, pool, totals in views(seed, states, originals, old, rows):
            stream.write(json.dumps(encoded(record), separators=(',', ':')) + '\n')
            stream.flush()
    dump(output / 'errors.json', pool.vectors)
    controls = {}
    for sign in ('pos', 'neg'):
        d, g = states[sign + '_D'], states[sign + '_G']
        controls[sign + '_D_G'] = dict(same_payload=d.payload == g.payload,
            different_exceptions=d.exceptions != g.exceptions,
            both_lossless_unavailable=all(r['exact'] is None for r in rows
                                         if r['id'] in (sign + '_D', sign + '_G')))
        d, e = states['range_' + sign + '_D'], states['range_' + sign + '_E']
        controls['range_' + sign] = dict(same_payload=d.payload == e.payload,
                                        different_exceptions=d.exceptions != e.exceptions)
    controls['excluded_endpoint'] = dict(source=F(11, 4), epsilon=F(1, 4), witness=F(3),
        endpoint=F(5, 2), target=[F(n, 2) for n in range(-5, 6)],
        direct_distance=F(1, 4), membership=False)
    dump(output / 'controls.json', controls)
    report = dict(source_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'],
        cwd=ROOT, text=True).strip(), source_files={f: sha256((ROOT / f).read_bytes()).hexdigest()
                                                 for f in FILES},
        seed_sha256=SEED_SHA, scalar_rows=count, native_fixtures=len(rows),
        encoded_parents=len(states), initial_refusals=len(rows) - len(states),
        **totals, error_vectors=len(pool.vectors),
        cache_payloads={r['id']: dict(native_bytes=len(states[r['id']].payload),
            exception_bytes=len(states[r['id']].exceptions)) for r in rows if r['cache'] is not None},
        metadata_index_and_codec_cost_included=False, hardware_or_task_claim=False)
    dump(output / 'report.json', report)
    print(json.dumps(encoded(report)), flush=True)


if __name__ == '__main__':
    main()
