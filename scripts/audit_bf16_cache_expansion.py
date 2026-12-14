"""Audit BF16 expansion with old bitfield oracles, without the new candidate."""

import argparse
import base64
from collections import Counter
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import struct
import zipfile

from audit_floating_observations import PARAMETERS, binary, check_fields, fresh, rational, source
from audit_safe_retargeting import allowed, fp8, nearest_word

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / 'reports/statistics/2026-12-14-safe-retargeting/evidence.zip'
SEED_SHA = '1e97a0ef9713f5ccfa080cd3d2a0ba2d3dbc8795d11948b48016f22d95e99b34'
CASES_SHA = 'ebbbcdd6e89e03da8528c2bb3c298199bd3b4b5996cc09f1bc799ef103f21170'
E4, E5 = 'e4m3fn', 'e5m2'
LIMIT = 255 * binary(120)


def data(text):
    return base64.b64decode(text, validate=True)


def values(raw):
    assert len(raw) % 2 == 0
    return tuple(source(item[0]) for item in struct.iter_unpack('<H', raw))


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


def seed_groups():
    assert sha256(SEED.read_bytes()).hexdigest() == SEED_SHA
    with zipfile.ZipFile(SEED) as archive:
        raw = archive.read('cases.jsonl')
    assert sha256(raw).hexdigest() == CASES_SHA
    result = {}
    for line in raw.splitlines():
        row = json.loads(line)
        for index, group in enumerate(row['groups']):
            result[f"seed:{row['id']}:{index}"] = (group, dict(seed_id=row['id'], seed_group=index))
    assert len(result) == 532
    return result


def check_dense(dense):
    assert rational(dense['epsilon']) == binary(-26)
    assert len(dense['groups']) == 3
    originals = []
    for index, pair in enumerate(((0x3f80, 0x3f90), (0x3f80, 0x3300),
                                  (0xbf80, 0xbf90))):
        group = dense['groups'][index]
        assert data(group['source_words']) == struct.pack('<128H', *(pair * 64))
        xs = values(data(group['source_words']))
        assert len(xs) == 128 and all(xs)
        originals.append(xs)
        header, stored = group['header'], group['stored']
        epsilon = rational(header['epsilon'])
        assert epsilon == binary(-26) and rational(header['maximum']) == max(map(abs, xs))
        check_fields(xs, epsilon, header['failure'], header['required_precision'])
        eligible = [name for name in (E5, E4) if allowed(xs, name, fresh(xs, name), epsilon)]
        assert eligible == ([E5] if index == 1 else [E4])
        name, scale = stored['format'], stored['scale']
        assert name == eligible[0] and scale == header['failure'] - 1 - PARAMETERS[name][1]
        assert allowed(xs, name, scale, epsilon)
        assert not allowed(xs, name, scale+1, epsilon)
        assert stored['source_id'] == f'dense:{index}' and stored['epoch'] == 5
        assert data(stored['payload']) == bytes(nearest_word(x, name, scale) for x in xs)
    for name in (E4, E5):
        finest_cover = max(fresh(xs, name) for xs in originals)
        assert not all(allowed(xs, name, finest_cover, binary(-26)) for xs in originals)
    assert dense['common_fp8'] == []
    assert (dense['cached_value_bytes'], dense['original_value_bytes'],
            dense['emitted_bf16_lhs_bytes']) == (384, 768, 768)


def check_records(rows, dense, seed, *, stream=None):
    check_dense(dense)
    expected = dict(seed)
    for index, group in enumerate(dense['groups']):
        expected[f'dense:{index}'] = (group, dict(dense_group=index))
    assert len(rows) == len(expected) == 535
    assert len({row['id'] for row in rows}) == len(rows)
    counts = Counter()
    changed = saturated = 0
    for row in rows:
        group, reference = expected.pop(row['id'])
        assert {key: row[key] for key in reference} == reference
        raw = data(group['source_words'])
        original, output = values(raw), values(data(row['output']))
        assert len(output) == len(original)
        epsilon = rational(group['header']['epsilon'])
        if group['stored'] is None:
            assert row['mode'] == 'raw_bf16' and data(row['output']) == raw
            physical = original
        else:
            assert row['mode'] == 'expanded_fp8'
            stored = group['stored']
            physical = tuple(fp8(word, stored['format']) * binary(stored['scale'])
                             for word in data(stored['payload']))
            assert len(physical) == len(output)
        expected_output = tuple(max(-LIMIT, min(LIMIT, y)) for y in physical)
        assert output == expected_output
        errors = tuple(abs(x-y) for x, y in zip(original, output, strict=True))
        assert tuple(map(rational, row['errors'])) == errors
        assert all(error <= epsilon for error in errors)
        changed += sum(x != y for x, y in zip(original, output, strict=True))
        saturated += sum(abs(y) > LIMIT for y in physical)
        counts[row['mode']] += 1
        if row['id'].startswith('dense:'):
            assert data(row['output']) == raw
        if stream is not None:
            stream.write(json.dumps(serialized(dict(id=row['id'], output=output,
                original_errors=errors, range_clipped=sum(abs(y) > LIMIT for y in physical))),
                separators=(',', ':'))+'\n')
            stream.flush()
    assert not expected and counts == dict(expanded_fp8=534, raw_bf16=1)
    return dict(records=len(rows), counts=dict(counts), changed_source_values=changed,
                clipped_carrier_values=saturated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    directory = parser.parse_args().directory
    rows = [json.loads(line) for line in (directory / 'cases.jsonl').read_text().splitlines()]
    dense = json.loads((directory / 'dense.json').read_text())
    seed = seed_groups()
    with (directory / 'oracle.jsonl').open('w') as stream:
        result = check_records(rows, dense, seed, stream=stream)
    assert json.loads((directory / 'controls.json').read_text()) == {
        'version': 'refused', 'epsilon': 'refused', 'frame': 'refused',
        'later_clipped_3.5u': 'not_bf16'}
    report = json.loads((directory / 'report.json').read_text())
    assert report['seed_sha256'] == SEED_SHA and report['seed_cases_sha256'] == CASES_SHA
    assert report['counts'] == result['counts']
    for name, digest in report['source_files'].items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == digest
    rejected = []
    for label in ('output', 'error', 'missing_group', 'dense_source'):
        altered, new_dense = deepcopy(rows), deepcopy(dense)
        if label == 'output':
            altered[0]['output'] = base64.b64encode(b'\x00\x00' + data(altered[0]['output'])[2:]).decode()
        elif label == 'error':
            altered[0]['errors'][0] = [1, 1]
        elif label == 'missing_group':
            altered.pop()
        else:
            raw = data(new_dense['groups'][0]['source_words'])
            new_dense['groups'][0]['source_words'] = base64.b64encode(b'\x00\x00' + raw[2:]).decode()
        try:
            check_records(altered, new_dense, seed)
        except (AssertionError, KeyError, ValueError):
            rejected.append(label)
        else:
            raise AssertionError(f'undetected evidence corruption: {label}')
    audit = dict(status='passed', **result, corruptions_rejected=rejected,
                 mathematical_proof_machine_checked=False,
                 task_quality_or_native_device_tested=False)
    (directory / 'audit.json').write_text(json.dumps(audit, separators=(',', ':'))+'\n')
    print(json.dumps(audit))


if __name__ == '__main__':
    main()
