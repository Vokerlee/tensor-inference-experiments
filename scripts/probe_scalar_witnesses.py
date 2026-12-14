"""Preserve the complete frozen integer domain and native copied-view records."""

import argparse
import base64
from dataclasses import asdict
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess

from audit_floating_observations import direct_error, source
from floating_observations import E4, E5, covering, power
from safe_retargeting import Refused, decode, encode as old_encode
from scalar_witnesses import encode, observe_view, retarget_view, scalar

ROOT = Path(__file__).resolve().parents[1]
FILES = ['scripts/scalar_witnesses.py', 'scripts/probe_scalar_witnesses.py',
         'scripts/audit_scalar_witnesses.py', 'tests/test_scalar_witnesses.py',
         '.github/workflows/scalar-witnesses.yml', 'scripts/safe_retargeting.py',
         'scripts/floating_observations.py', 'scripts/audit_floating_observations.py',
         'scripts/audit_safe_retargeting.py', 'scripts/research_log_capsule.py']


def encoded(value):
    if isinstance(value, F):
        return [value.numerator, value.denominator]
    if isinstance(value, bytes):
        return base64.b64encode(value).decode()
    if isinstance(value, dict):
        return {key: encoded(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [encoded(item) for item in value]
    return value


def word(value):
    return struct.unpack('<I', struct.pack('<f', float(value)))[0] >> 16


def fixtures():
    u = power(-133)
    rows = []
    for sign, label in ((1, 'pos'), (-1, 'neg')):
        for suffix, second in (('D', F(137, 128)), ('E', F(9, 8))):
            rows.append((label+'_'+suffix, (sign*F(9, 8), sign*second), F(3, 32)))
        for suffix, second in (('D', 3*u), ('E', 5*u)):
            rows.append(('range_'+label+'_'+suffix, (sign*8*u, sign*second), u))
    rows.extend([
        ('precision', (F(37, 4), F(1)), F(3, 4)),
        ('signed_precision', (F(-37, 4), F(1)), F(3, 4)),
        ('extreme', (255*power(120), -255*power(120)), power(126)),
        ('zero', (F(0), F(0)), F(1, 16)),
        ('ray', (power(-25), -power(-25)), power(-24)),
        ('refuse', (F(1), F(17, 16)), power(-26)),
        ('e4_only', (F(1), F(9, 8)), power(-26)),
        ('e5_only', (F(1), power(-25)), power(-26)),
        ('both', (F(1), F(1, 8)), power(-26)),
        ('tiny', (3*u, -3*u), u),
        ('included_boundary', (F(4), F(5)), F(1)),
        ('rational_epsilon', (F(137, 128), F(9, 8)), F(1, 10)),
    ])
    assert len(rows) == 20
    for name, pair, epsilon in rows:
        pair_words = (0, 0x8000) if name == 'zero' else tuple(map(word, pair))
        yield name, tuple(pair_words * 64), epsilon


def native_records():
    rows, states, old_states, originals = [], {}, {}, {}
    for name, words, epsilon in fixtures():
        identity = name.rsplit('_', 1)[0] if name.endswith(('_D', '_E')) else name
        values = tuple(source(w) for w in words)
        bindings = dict(source_id='source:'+identity, epoch=3)
        try:
            new = encode(words, epsilon, **bindings)
        except Refused:
            new = None
        try:
            old = old_encode(values, epsilon, **bindings)
        except Refused:
            old = None
        assert (new is None) == (old is None) == (name == 'refuse')
        if new is not None:
            assert new.header == old.header
            states[name], old_states[name] = new, old
        originals[name] = values
        rows.append(dict(id=name, epsilon=epsilon,
            source_words=struct.pack('<128H', *words),
            scalars=[asdict(scalar(w, epsilon)) for w in words],
            new=None if new is None else asdict(new),
            old=None if old is None else asdict(old)))
    return rows, states, old_states, originals


def profiles(states):
    indices = dict(all=tuple(range(128)), odd=tuple(range(1, 128, 2)),
                   even=tuple(range(0, 128, 2)), dup=(1, 1, 0, 127),
                   mixed=(127, 0, 65, 2))
    for name in states:
        for label, selection in indices.items():
            yield name+':'+label, (name,), tuple((0, i) for i in selection)
    yield 'cross_D', ('pos_D', 'neg_D'), ((0, 1), (1, 1), (0, 65), (1, 127))


def outcome(groups, coordinates, name, scale, epsilon, originals):
    bindings = tuple((g.source_id, g.epoch) for g in groups)
    try:
        payload = retarget_view(groups, coordinates, name, scale,
                                epsilon=epsilon, expected_bindings=bindings)
    except Refused:
        return dict(accepted=False)
    errors = [abs(decode(w, name)*power(scale)-x)
              for w, x in zip(payload, originals, strict=True)]
    assert all(error <= epsilon for error in errors)
    return dict(accepted=True, payload=payload, errors=errors)


def view_record(identifier, names, coordinates, states, old_states, originals):
    groups, baseline = tuple(states[n] for n in names), tuple(old_states[n] for n in names)
    epsilon = groups[0].header.epsilon
    bindings = tuple((g.source_id, g.epoch) for g in groups)
    header, values = observe_view(groups, coordinates, epsilon=epsilon, expected_bindings=bindings)
    old_header, _ = observe_view(baseline, coordinates, epsilon=epsilon, expected_bindings=bindings)
    source_values = [originals[names[g]][i] for g, i in coordinates]
    options = set()
    for book in (E4, E5):
        lower = covering(header.maximum, book)
        scales = {lower-1, lower, lower+1, 0}
        if header.failure is not None:
            upper = header.failure-1-book.quantum
            scales.update((upper, upper+1))
        options.update((book.name, a) for a in scales)
    if identifier.startswith('range_') and identifier.endswith(':odd'):
        options.add((E4.name, -140))
    queries = []
    for name, scale in sorted(options):
        new = outcome(groups, coordinates, name, scale, epsilon, source_values)
        old = outcome(baseline, coordinates, name, scale, epsilon, source_values)
        assert not old['accepted'] or new['accepted']
        queries.append(dict(format=name, scale=scale, new=new, old=old))
    return dict(id=identifier, parents=names, coordinates=coordinates, epsilon=epsilon,
                observation=asdict(header), old_observation=asdict(old_header), queries=queries)


def controls(rows):
    by_id = {row['id']: row for row in rows}
    result = {}
    for label in ('pos', 'neg'):
        left, right = by_id[label+'_D'], by_id[label+'_E']
        assert left['old'] == right['old'] and left['new'] != right['new']
        result[label+'_old_collision_new_distinct'] = True
        left, right = by_id['range_'+label+'_D'], by_id['range_'+label+'_E']
        assert left['new'] == right['new']
        u = power(-133)
        result['range_'+label] = dict(same_new_state=True,
            source_safe=[direct_error((sign*x,), E4.name, -140) <= u
                         for x in (3*u, 5*u) for sign in ([1] if label == 'pos' else [-1])])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    directory = parser.parse_args().output
    directory.mkdir(parents=True, exist_ok=False)
    count = 0
    with (directory/'scalars.jsonl').open('w') as stream:
        for m in range(1, 256, 2):
            source_word = word(m)
            for n in range(m):
                item = scalar(source_word, F(2*n+1, 2))
                _, _, allowance, lower, upper, difference, shift, coefficient = item.trace
                assert allowance == n and item.value.denominator == 1
                row = [m, n, source_word, int(item.value), item.precision, item.failure,
                       lower, upper, difference, shift, coefficient, abs(int(item.value)-m)]
                stream.write(json.dumps(row, separators=(',', ':'))+'\n')
                stream.flush()
                count += 1
    assert count == 16384
    rows, states, old_states, originals = native_records()
    (directory/'native.json').write_text(json.dumps(encoded(rows), separators=(',', ':'))+'\n')
    view_count = 0
    with (directory/'views.jsonl').open('w') as stream:
        for identifier, names, coordinates in profiles(states):
            row = view_record(identifier, names, coordinates, states, old_states, originals)
            stream.write(json.dumps(encoded(row), separators=(',', ':'))+'\n')
            stream.flush()
            view_count += 1
    assert view_count == 96
    (directory/'controls.json').write_text(json.dumps(encoded(controls(rows)))+'\n')
    report = dict(source_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip(),
        source_files={p: sha256((ROOT/p).read_bytes()).hexdigest() for p in FILES},
        scalar_rows=count, native_fixtures=len(rows), encoded_parents=len(states),
        initial_refusals=1, view_profiles=view_count, source_used_by_view_api=False,
        candidate_calls_old_search_loops=False, native_device_execution=False)
    (directory/'report.json').write_text(json.dumps(report, separators=(',', ':'))+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
