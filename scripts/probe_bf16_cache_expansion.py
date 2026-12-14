"""Preserve source-free BF16 expansion of an immutable audited FP8 seed."""

import argparse
import base64
from dataclasses import asdict, replace
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import zipfile

from audit_floating_observations import source
from bf16_cache_expansion import bf16_word, expand
from floating_observations import E4, E5, FixedObservation, covering, power
from safe_retargeting import Refused, StoredGroup, admitted, encode

ROOT = Path(__file__).resolve().parents[1]
SEED = 'reports/statistics/2026-12-14-safe-retargeting/evidence.zip'
SEED_SHA = '1e97a0ef9713f5ccfa080cd3d2a0ba2d3dbc8795d11948b48016f22d95e99b34'
CASES_SHA = 'ebbbcdd6e89e03da8528c2bb3c298199bd3b4b5996cc09f1bc799ef103f21170'
FILES = ['scripts/bf16_cache_expansion.py', 'scripts/probe_bf16_cache_expansion.py',
         'scripts/audit_bf16_cache_expansion.py', 'tests/test_bf16_cache_expansion.py',
         '.github/workflows/bf16-cache-expansion.yml', 'scripts/safe_retargeting.py',
         'scripts/floating_observations.py', 'scripts/audit_floating_observations.py',
         'scripts/audit_safe_retargeting.py', 'scripts/research_log_capsule.py', SEED]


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


def values(raw):
    return tuple(source(word[0]) for word in struct.iter_unpack('<H', raw))


def retained(group):
    if group['stored'] is None:
        return None
    header = dict(group['header'])
    for key in ('epsilon', 'maximum'):
        header[key] = F(*header[key])
    state = dict(group['stored'])
    state['payload'] = base64.b64decode(state['payload'], validate=True)
    return StoredGroup(header=FixedObservation(**header), **state)


def record(identifier, raw, group, **reference):
    original = values(raw)
    if group is None:
        return dict(id=identifier, mode='raw_bf16', output=raw,
                    errors=[F(0)] * len(original), **reference)
    before = (group.payload, group.header, group.format, group.scale)
    output = expand((group,), epsilon=group.header.epsilon,
                    expected_bindings=((group.source_id, group.epoch),))[0]
    assert before == (group.payload, group.header, group.format, group.scale)
    errors = [abs(x-y) for x, y in zip(original, values(output), strict=True)]
    assert all(error <= group.header.epsilon for error in errors)
    return dict(id=identifier, mode='expanded_fp8', output=output,
                errors=errors, **reference)


def dense():
    epsilon = power(-26)
    rows, groups = [], []
    for index, pair in enumerate(((0x3f80, 0x3f90), (0x3f80, 0x3300),
                                  (0xbf80, 0xbf90))):
        raw = struct.pack('<128H', *(pair * 64))
        group = encode(values(raw), epsilon, source_id=f'dense:{index}', epoch=5)
        groups.append(group)
        rows.append(dict(source_words=raw, header=asdict(group.header),
                         stored=dict(source_id=group.source_id, epoch=group.epoch,
                                     format=group.format, scale=group.scale,
                                     payload=group.payload)))
    options = []
    for book in (E4, E5):
        scale = max(covering(g.header.maximum, book) for g in groups)
        if all(admitted(g.header, book.name, scale) for g in groups):
            options.append([book.name, scale])
    assert not options
    payloads = expand(groups, epsilon=epsilon,
                      expected_bindings=tuple((g.source_id, g.epoch) for g in groups))
    assert payloads == tuple(row['source_words'] for row in rows)
    return dict(groups=rows, epsilon=epsilon, common_fp8=options,
                cached_value_bytes=384, original_value_bytes=768,
                emitted_bf16_lhs_bytes=768)


def controls():
    group = encode((F(1),), power(-26), source_id='controls', epoch=5)
    outcomes = {}
    for label, item, eps, binding in [
        ('version', group, group.header.epsilon, (('controls', 6),)),
        ('epsilon', group, group.header.epsilon * 2, (('controls', 5),)),
        ('frame', replace(group, scale=group.scale+1), group.header.epsilon,
         (('controls', 5),)),
    ]:
        try:
            expand((item,), epsilon=eps, expected_bindings=binding)
        except Refused:
            outcomes[label] = 'refused'
        else:
            raise AssertionError(label)
    try:
        bf16_word(F(7, 2) * power(-133))
    except ValueError:
        outcomes['later_clipped_3.5u'] = 'not_bf16'
    else:
        raise AssertionError('an inexact BF16 intermediate was rounded')
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    directory = parser.parse_args().output
    directory.mkdir(parents=True, exist_ok=False)
    seed = (ROOT / SEED).read_bytes()
    assert sha256(seed).hexdigest() == SEED_SHA
    with zipfile.ZipFile(ROOT / SEED) as archive:
        cases = archive.read('cases.jsonl')
    assert sha256(cases).hexdigest() == CASES_SHA
    counts = dict(expanded_fp8=0, raw_bf16=0)
    with (directory / 'cases.jsonl').open('w') as stream:
        for line in cases.splitlines():
            row = json.loads(line)
            for index, group in enumerate(row['groups']):
                result = record(f"seed:{row['id']}:{index}",
                    base64.b64decode(group['source_words'], validate=True), retained(group),
                    seed_id=row['id'], seed_group=index)
                counts[result['mode']] += 1
                stream.write(json.dumps(encoded(result), separators=(',', ':'))+'\n')
                stream.flush()
        new = dense()
        for index, group in enumerate(new['groups']):
            result = record(f'dense:{index}', group['source_words'],
                            retained(encoded(group)), dense_group=index)
            counts[result['mode']] += 1
            stream.write(json.dumps(encoded(result), separators=(',', ':'))+'\n')
            stream.flush()
    assert counts == dict(expanded_fp8=534, raw_bf16=1)
    (directory / 'dense.json').write_text(json.dumps(encoded(new), separators=(',', ':'))+'\n')
    (directory / 'controls.json').write_text(json.dumps(controls())+'\n')
    report = dict(source_revision=subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip(),
        source_files={path: sha256((ROOT/path).read_bytes()).hexdigest() for path in FILES},
        seed_sha256=SEED_SHA, seed_cases_sha256=CASES_SHA, counts=counts,
        original_source_used_by_expansion=False, original_bits_required=False,
        native_device_execution=False)
    (directory / 'report.json').write_text(json.dumps(report, separators=(',', ':'))+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
