"""Preserve every finite source, retained byte and queried retargeted output."""

import argparse
import base64
from dataclasses import asdict
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess

from floating_observations import E4, E5, covering, observe, power
from safe_retargeting import Refused, admitted, decode, encode, nearest_word, retarget

ROOT = Path(__file__).resolve().parents[1]
FILES = ['scripts/safe_retargeting.py', 'scripts/probe_safe_retargeting.py',
         'scripts/audit_safe_retargeting.py', 'tests/test_safe_retargeting.py',
         '.github/workflows/safe-retargeting.yml', 'scripts/floating_observations.py',
         'scripts/audit_floating_observations.py', 'scripts/research_log_capsule.py']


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


def words(values):
    return [struct.unpack('<I', struct.pack('<f', float(x)))[0] >> 16 for x in values]


def padded(values):
    return tuple(values) + (F(0),) * (128 - len(values))


def fixtures():
    q, epsilon = power(-9), 3 * power(-11)
    anchors = (F(448), F(9, 8), 2 * q)
    for sign in (1, -1):
        for word in range(127):
            sides = (-1, 1) if word in range(1, 16, 2) else (0,)
            for side in sides:
                x = (word + F(side, 4)) * q if side else decode(word, E4.name)
                yield dict(id=f'rne_{sign}_{word}_{side}', family='rne', sign=sign,
                           word=word, side=side, epsilon=epsilon,
                           values=[padded(anchors + (sign * x,))])
    for sign in (1, -1):
        for word in range(119):
            if sign < 0 and not word:
                continue
            yield dict(id=f'error_{sign}_{word}', family='error', sign=sign,
                       word=word, side=0, epsilon=epsilon,
                       values=[padded(anchors + (sign * 2 * decode(word, E4.name),))])
    tiny = power(-133)
    core = {
        'collision_D': ((F(256), 2*q, 3*q/4), epsilon),
        'collision_E': ((F(256), 2*q, 5*q/4), epsilon),
        'min_precision': ((F(37, 4), F(1)), F(3, 4)),
        'clip': ((F(448),), F(64)),
        'menu': ((F(1), F(5, 8)), F(1, 2)),
        'all_zero': ((F(0), F(0)), power(-26)),
        'ray_positive': ((power(-25),), power(-24)),
        'ray_negative': ((-power(-25),), power(-24)),
        'refuse': ((F(1), F(17, 16)), power(-26)),
        'subnormal': ((3*tiny,), tiny),
        'max_bf16': ((255*power(120),), power(126)),
        'e4_only': ((F(1), F(9, 8)), power(-26)),
        'e5_only': ((power(-25), F(1)), power(-26)),
        'both': ((F(1), F(1, 8)), power(-26)),
        'signed': ((F(-1), F(9, 8), -2*q), F(3, 4)),
    }
    for name, (values, eps) in core.items():
        yield dict(id=name, family='core', epsilon=eps,
                   values=[padded(values) if name.startswith('collision') else values])
    for name in ('collision_D', 'collision_E'):
        yield dict(id=name+'_context', family='join', epsilon=epsilon,
                   values=[padded(core[name][0]), padded((F(512),))])
    for name, third in [('mixed_refusal', core['e5_only'][0]),
                        ('mixed_valid', (F(-9, 8), F(-1)))]:
        yield dict(id=name, family='join', epsilon=power(-26),
                   values=[core['e4_only'][0], core['both'][0], third])


def record(row):
    epsilon, name = row['epsilon'], row['id']
    result = {key: value for key, value in row.items() if key != 'values'}
    groups, snapshots = [], []
    for index, values in enumerate(row['values']):
        original = words(values)
        if row['family'] == 'rne' and row['sign'] < 0 and not values[3]:
            original[3] = 0x8000
        header = observe(values, epsilon)
        try:
            group = encode(values, epsilon, source_id=f'{name}:{index}', epoch=3)
        except Refused:
            group = None
        groups.append(group)
        snapshots.append(dict(source_words=base64.b64encode(struct.pack(
            '<'+'H'*len(original), *original)).decode(), header=asdict(header),
            stored=None if group is None else dict(source_id=group.source_id,
                epoch=group.epoch, format=group.format, scale=group.scale,
                payload=group.payload)))
    result['groups'], result['queries'], result['rejections'] = snapshots, [], []
    if any(group is None for group in groups):
        result['encoding_refused'] = True
        return result
    bindings = tuple((group.source_id, group.epoch) for group in groups)
    options = ([(E4.name, 0), (E4.name, 1)] if row['family'] in ('rne', 'error')
               or name in ('collision_D', 'collision_E') else
               [(book.name, a) for book in (E4, E5) for a in range(-150, 151)])
    for target, scale in options:
        if not all(admitted(group.header, target, scale) for group in groups):
            continue
        payloads = retarget(groups, target, scale, epsilon=epsilon,
                            expected_bindings=bindings)
        errors = [[abs(decode(word, target)*power(scale)-x)
                   for word, x in zip(payload, values, strict=True)]
                  for payload, values in zip(payloads, row['values'], strict=True)]
        result['queries'].append(dict(format=target, scale=scale,
                                      payloads=payloads, errors=errors))
    rejected = set()
    for book in (E4, E5):
        lower = [covering(g.header.maximum, book) for g in groups if g.header.maximum]
        if lower:
            rejected.add((book.name, max(lower)-1))
        upper = [g.header.failure-1-book.quantum for g in groups
                 if g.header.failure is not None]
        if upper:
            rejected.add((book.name, min(upper)+1))
    for target, scale in sorted(rejected):
        try:
            retarget(groups, target, scale, epsilon=epsilon, expected_bindings=bindings)
        except Refused:
            result['rejections'].append([target, scale])
        else:
            raise AssertionError('an outside-boundary query was accepted')
    if result['queries']:
        query = result['queries'][0]
        wrong = ((bindings[0][0], 4),) + bindings[1:]
        try:
            retarget(groups, query['format'], query['scale'], epsilon=epsilon,
                     expected_bindings=wrong)
        except Refused:
            result['binding_rejected'] = True
        else:
            raise AssertionError('a different source version was accepted')
    if row['family'] == 'rne':
        x = row['values'][0][3]
        result['source_rne_pair'] = [nearest_word(x, E4.name, a) for a in (0, 1)]
    return result


def controls():
    rows = []
    for name, values, eps, old, target in [
        ('wrong_precision', (F(37, 4), F(1)), F(3, 4), (E4.name, 9), (E5.name, 16)),
        ('menu_hole', (F(1), F(5, 8)), F(1, 2), (E5.name, 15), (E4.name, 9)),
    ]:
        first = bytes(nearest_word(x, *old) for x in values)
        second = bytes(nearest_word(decode(w, old[0])*power(old[1]), *target)
                       for w in first)
        errors = [abs(decode(w, target[0])*power(target[1])-x)
                  for w, x in zip(second, values, strict=True)]
        rows.append(dict(name=name, source_words=words(values), epsilon=eps,
                         old=old, target=target, first=first, second=second, errors=errors))
    try:
        encode((F(1), F(5, 8)), F(1, 2), source_id='menu',
               storage_menu={E5.name: (15,), E4.name: (9,)})
    except Refused:
        rows.append(dict(name='menu_refused', refused=True))
    else:
        raise AssertionError('unavailable prescribed storage scale was substituted')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    directory = parser.parse_args().output
    directory.mkdir(parents=True, exist_ok=False)
    counts = {}
    with (directory/'cases.jsonl').open('w') as stream:
        for row in fixtures():
            stream.write(json.dumps(encoded(record(row)), separators=(',', ':'))+'\n')
            stream.flush()
            counts[row['family']] = counts.get(row['family'], 0)+1
    assert counts == dict(rne=270, error=237, core=15, join=4)
    (directory/'controls.json').write_text(json.dumps(encoded(controls()), separators=(',', ':'))+'\n')
    report = dict(source_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip(),
                  source_files={path: sha256((ROOT/path).read_bytes()).hexdigest() for path in FILES},
                  counts=counts, original_source_used_by_retarget=False,
                  exact_rne_required=False, native_device_execution=False)
    (directory/'report.json').write_text(json.dumps(report, separators=(',', ':'))+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
