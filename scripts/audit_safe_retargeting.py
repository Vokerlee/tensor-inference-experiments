"""Independent exact-codebook audit; imports neither new candidate nor producer."""

import argparse
import base64
from bisect import bisect_left
from collections import Counter
from copy import deepcopy
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import struct

from audit_floating_observations import (
    PARAMETERS, binary, check_fields, codebook, direct_error, fresh, rational, source,
)

ROOT = Path(__file__).resolve().parents[1]
E4, E5 = 'e4m3fn', 'e5m2'
CORE = {'collision_D', 'collision_E', 'min_precision', 'clip', 'menu', 'all_zero',
        'ray_positive', 'ray_negative', 'refuse', 'subnormal', 'max_bf16',
        'e4_only', 'e5_only', 'both', 'signed'}
JOINS = {'collision_D_context', 'collision_E_context', 'mixed_refusal', 'mixed_valid'}


def fp8(word, name):
    assert type(word) is int and 0 <= word < 256
    if name == E4:
        exponent, fraction = (word & 127) // 8, word & 7
        assert exponent != 15 or fraction != 7
        magnitude = (fraction if not exponent else 8+fraction) * binary(-9 if not exponent else exponent-10)
    else:
        assert name == E5
        exponent, fraction = (word & 127) // 4, word & 3
        assert exponent != 31
        magnitude = (fraction if not exponent else 4+fraction) * binary(-16 if not exponent else exponent-17)
    return -magnitude if word & 128 else magnitude


@lru_cache(maxsize=2)
def raw_words(name):
    result = {}
    for word in range(256):
        try:
            value = fp8(word, name)
        except AssertionError:
            continue
        result.setdefault(value, word)
    assert tuple(sorted(result)) == codebook(name)
    return result


@lru_cache(maxsize=8192)
def nearest_word(value, name, scale):
    normalized = value / binary(scale)
    ordered = codebook(name)
    index = bisect_left(ordered, normalized)
    options = ordered[max(0, index-1):min(len(ordered), index+1)]
    return min((raw_words(name)[x] for x in options),
               key=lambda w: (abs(fp8(w, name)-normalized), w & 1, w))


def data(value):
    return base64.b64decode(value, validate=True)


def words(group):
    raw = data(group['source_words'])
    assert len(raw) % 2 == 0
    return list(struct.unpack('<'+'H'*(len(raw)//2), raw))


def allowed(values, name, scale, epsilon):
    unique = tuple(sorted(set(values)))
    return (max(map(abs, unique), default=F(0)) <= PARAMETERS[name][2]*binary(scale)
            and direct_error(unique, name, scale) <= epsilon)


def serialize(value):
    if isinstance(value, F):
        return [value.numerator, value.denominator]
    if isinstance(value, bytes):
        return base64.b64encode(value).decode()
    if isinstance(value, dict):
        return {key: serialize(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [serialize(item) for item in value]
    return value


def check_record(row):
    epsilon = rational(row['epsilon'])
    assert epsilon > 0
    originals, stored, headers = [], [], []
    for index, group in enumerate(row['groups']):
        values = tuple(source(w) for w in words(group))
        header = group['header']
        assert rational(header['epsilon']) == epsilon
        assert rational(header['maximum']) == max(map(abs, values), default=F(0))
        check_fields(values, epsilon, header['failure'], header['required_precision'])
        originals.append(values)
        headers.append(header)
        item = group['stored']
        eligible = [name for name in (E5, E4)
                    if allowed(values, name, fresh(values, name), epsilon)]
        if item is None:
            assert not eligible and row.get('encoding_refused')
            stored.append(None)
            continue
        assert item['source_id'] == f"{row['id']}:{index}" and item['epoch'] == 3
        payload = data(item['payload'])
        assert len(payload) == len(values)
        maximum = max(map(abs, values), default=F(0))
        if maximum <= epsilon:
            assert item['format'] == E5 and item['scale'] == 0 and not any(payload)
        else:
            assert eligible and item['format'] == eligible[0]
            name, scale = item['format'], item['scale']
            assert allowed(values, name, scale, epsilon)
            assert not allowed(values, name, scale+1, epsilon)
            assert payload == bytes(nearest_word(x, name, scale) for x in values)
        stored.append(tuple(fp8(w, item['format'])*binary(item['scale']) for w in payload))
    if any(item is None for item in stored):
        assert not row['queries'] and not row['rejections']
        return dict(id=row['id'], encoding_refused=True)
    if row['family'] in ('rne', 'error') or row['id'] in ('collision_D', 'collision_E'):
        options = [(E4, 0), (E4, 1)]
    else:
        options = [(name, scale) for name in (E4, E5) for scale in range(-150, 151)]
    expected = [(name, scale) for name, scale in options
                if all(allowed(xs, name, scale, epsilon) for xs in originals)]
    assert [(q['format'], q['scale']) for q in row['queries']] == expected
    expected_rejections = set()
    for name in (E4, E5):
        lows = [fresh(xs, name) for xs in originals if any(xs)]
        if lows:
            expected_rejections.add((name, max(lows)-1))
        highs = [h['failure']-1-PARAMETERS[name][1] for h in headers if h['failure'] is not None]
        if highs:
            expected_rejections.add((name, min(highs)+1))
    assert {tuple(x) for x in row['rejections']} == expected_rejections
    for name, scale in expected_rejections:
        assert not all(allowed(xs, name, scale, epsilon) for xs in originals)
    answers, differences = [], 0
    for query in row['queries']:
        name, scale = query['format'], query['scale']
        bound = PARAMETERS[name][2]*binary(scale)
        assert len(query['payloads']) == len(originals) == len(query['errors'])
        errors, reference = [], []
        for original, retained, raw, recorded in zip(originals, stored, query['payloads'], query['errors'], strict=True):
            payload = data(raw)
            assert len(payload) == len(original)
            expected_values = tuple(min(bound, max(-bound, y)) for y in retained)
            actual = tuple(fp8(w, name)*binary(scale) for w in payload)
            assert actual == expected_values
            loss = [abs(a-x) for a, x in zip(actual, original, strict=True)]
            assert max(loss, default=F(0)) <= epsilon
            assert [rational(x) for x in recorded] == loss
            fresh_codes = bytes(nearest_word(x, name, scale) for x in original)
            differences += sum(a != fp8(w, name)*binary(scale) for a, w in zip(actual, fresh_codes, strict=True))
            errors.append(loss)
            reference.append(fresh_codes)
        answers.append(dict(format=name, scale=scale, errors=errors, fresh_source_codes=reference))
    if expected:
        assert row['binding_rejected']
    if row['family'] in ('rne', 'error'):
        assert len(originals) == 1 and len(originals[0]) == 128
        q = binary(-9)
        x = originals[0][3]
        assert originals[0][:3] == (F(448), F(9, 8), 2*q)
        assert not any(originals[0][4:]) and epsilon == 3*q/4
        word, sign, side = row['word'], row['sign'], row['side']
        assert sign in (-1, 1)
        if row['family'] == 'rne':
            assert 0 <= word < 127
            assert side in (-1, 1) if word in range(1, 16, 2) else side == 0
            expected_x = (word+F(side, 4))*q if side else fp8(word, E4)
            assert row['id'] == f'rne_{sign}_{word}_{side}'
            reference = [nearest_word(x, E4, a) for a in (0, 1)]
            assert row['source_rne_pair'] == reference
        else:
            assert 0 <= word < 119 and side == 0 and not (sign < 0 and not word)
            expected_x = 2*fp8(word, E4)
            assert row['id'] == f'error_{sign}_{word}'
        assert x == sign*expected_x
        if row['family'] == 'rne' and sign < 0 and not x:
            assert words(row['groups'][0])[3] == 0x8000
        assert header['failure'] == -7 and header['required_precision'] == 4
        assert [(a['format'], a['scale']) for a in row['queries']] == [(E4, 0), (E4, 1)]
    return dict(id=row['id'], answers=answers, differs_from_fresh_rne=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    directory = parser.parse_args().directory
    rows = [json.loads(line) for line in (directory/'cases.jsonl').read_text().splitlines()]
    assert len(rows) == 526 and len({row['id'] for row in rows}) == 526
    assert Counter(row['family'] for row in rows) == dict(rne=270, error=237, core=15, join=4)
    assert {r['id'] for r in rows if r['family'] == 'core'} == CORE
    assert {r['id'] for r in rows if r['family'] == 'join'} == JOINS
    answers = []
    with (directory/'oracle.jsonl').open('w') as stream:
        for row in rows:
            result = check_record(row)
            answers.append(result)
            stream.write(json.dumps(serialize(result), separators=(',', ':'))+'\n')
            stream.flush()
    by_id = {r['id']: r for r in rows}
    signatures = set()
    for row in rows:
        if row['family'] == 'rne':
            x = source(words(row['groups'][0])[3])
            signatures.add(tuple(fp8(nearest_word(x, E4, a), E4)*binary(a) for a in (0, 1)))
    assert len(signatures) == 269
    separated = sorted(source(words(r['groups'][0])[3]) for r in rows if r['family'] == 'error')
    assert len(set(separated)) == 237 and min(b-a for a, b in zip(separated, separated[1:])) == 2*binary(-9)
    left, right = [tuple(source(w) for w in words(by_id[name]['groups'][0])) for name in ('collision_D', 'collision_E')]
    assert by_id['collision_D']['groups'][0]['header'] == by_id['collision_E']['groups'][0]['header']
    assert bytes(nearest_word(x, E4, 0) for x in left) == bytes(nearest_word(x, E4, 0) for x in right)
    assert nearest_word(left[2], E4, 1) != nearest_word(right[2], E4, 1)
    controls = json.loads((directory/'controls.json').read_text())
    assert [r['name'] for r in controls] == ['wrong_precision', 'menu_hole', 'menu_refused']
    for row in controls[:2]:
        xs = tuple(source(w) for w in row['source_words'])
        first = bytes(nearest_word(x, *row['old']) for x in xs)
        second = bytes(nearest_word(fp8(w, row['old'][0])*binary(row['old'][1]), *row['target']) for w in first)
        assert data(row['first']) == first and data(row['second']) == second
        loss = [abs(fp8(w, row['target'][0])*binary(row['target'][1])-x) for w, x in zip(second, xs, strict=True)]
        assert [rational(x) for x in row['errors']] == loss and max(loss) > rational(row['epsilon'])
    assert controls[2]['refused']
    corruptions = []
    for kind in ('source', 'epsilon', 'frame', 'stored_payload', 'target_payload'):
        bad = deepcopy(by_id['min_precision'])
        if kind == 'source':
            ws = words(bad['groups'][0]); ws[0] += 1
            bad['groups'][0]['source_words'] = base64.b64encode(struct.pack('<'+'H'*len(ws), *ws)).decode()
        elif kind == 'epsilon':
            bad['groups'][0]['header']['epsilon'][0] += 1
        elif kind == 'frame':
            bad['groups'][0]['stored']['scale'] += 1
        elif kind == 'stored_payload':
            payload = bytearray(data(bad['groups'][0]['stored']['payload'])); payload[0] ^= 1
            bad['groups'][0]['stored']['payload'] = base64.b64encode(payload).decode()
        else:
            payload = bytearray(data(bad['queries'][0]['payloads'][0])); payload[0] ^= 1
            bad['queries'][0]['payloads'][0] = base64.b64encode(payload).decode()
        try:
            check_record(bad)
        except (AssertionError, ValueError, KeyError):
            corruptions.append(kind)
        else:
            raise AssertionError('the independent auditor missed a prescribed corruption')
    report = json.loads((directory/'report.json').read_text())
    for path, digest in report['source_files'].items():
        assert sha256((ROOT/path).read_bytes()).hexdigest() == digest
    result = dict(status='passed', records=len(rows), queries=sum(len(r['queries']) for r in rows),
                  rne_numeric_signatures=len(signatures), separated_values=len(separated),
                  differs_from_fresh_rne=sum(r.get('differs_from_fresh_rne', 0) for r in answers),
                  corruptions_rejected=corruptions, mathematical_proofs_machine_checked=False,
                  task_quality_or_native_device_tested=False)
    assert result['differs_from_fresh_rne'] > 0
    (directory/'audit.json').write_text(json.dumps(result, separators=(',', ':'))+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
