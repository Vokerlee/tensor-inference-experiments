"""Independent word/finite-codebook/byte-span audit, without new candidate imports."""

import argparse
import base64
from bisect import bisect_left
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import zipfile

from audit_floating_observations import binary, codebook, fresh, grid, rational, source
from audit_safe_retargeting import fp8, nearest_word, raw_words

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {
    'reports/statistics/2026-12-14-scalar-witnesses/evidence.zip':
        'e050f80f3e9bf688ad1ad93cd56c39e67029a9264ebe4c03bfa261008cdd3740',
    'reports/statistics/2026-12-14-finite-native-cache/evidence.zip':
        '8794308ad70afb1b3ae6a763d56afb9bcd07ec33b314e0e6e3db8c377637bdff',
}


def data(s):
    return base64.b64decode(s, validate=True)


def unpack(s):
    raw = data(s)
    assert len(raw) % 2 == 0
    return tuple(struct.unpack('<' + 'H' * (len(raw) // 2), raw))


def frame_decode(raw, expected_mode):
    mode, n = struct.unpack_from('<BH', raw)
    assert mode == expected_mode and 1 <= n <= 65535
    if mode == 0:
        assert len(raw) == 3 + 2 * n
        return tuple(struct.unpack_from('<' + 'H' * n, raw, 3))
    if mode == 1:
        width, base = struct.unpack_from('<BH', raw, 3)
        assert width <= 16 and base % 2 ** width == 0
        start = 6
        dictionary = None
    else:
        assert mode == 2
        d = int.from_bytes(raw[3:5], 'little')
        assert 1 <= d <= n
        dictionary = tuple(struct.unpack_from('<' + 'H' * d, raw, 5))
        assert dictionary == tuple(sorted(set(dictionary)))
        start, width = 5 + 2 * d, (d - 1).bit_length()
    assert len(raw) == start + (n * width + 7) // 8
    packed = int.from_bytes(raw[start:], 'little')
    assert packed >> (n * width) == 0
    indices = tuple((packed >> (i * width)) % 2 ** width for i in range(n))
    if mode == 1:
        result = tuple(base + i for i in indices)
        assert width == (min(result) ^ max(result)).bit_length()
    else:
        assert all(i < len(dictionary) for i in indices)
        result = tuple(dictionary[i] for i in indices)
        assert tuple(sorted(set(result))) == dictionary
    return result


def comparison_frame(cache):
    if cache is None:
        return None
    payload, side = data(cache['payload']), data(cache['exceptions'])
    assert len(payload) == 128
    return struct.pack('<BHBh', 3, 128, ('e4m3fn', 'e5m2').index(cache['format']), cache['scale']) + payload + side


def check_caches(rows, scalar_rows, native_rows):
    scalar = {r['id']: r for r in scalar_rows}
    native = {r['id']: r for r in native_rows}
    order = list(native) + ['late_L', 'late_R', 'codec_raw', 'codec_prefix', 'codec_palette']
    assert len(rows) == 27 and [r['id'] for r in rows] == order
    result = {}
    controls = dict(codec_raw=(0x0001, 0x3f81, 0xbf82, 0x7f7f),
        codec_prefix=(0x3f80, 0x3f81, 0x3f82, 0x3f83) * 32,
        codec_palette=(0x3f80, 0xbf80) * 64)
    for row in rows:
        name = row['id']
        if name in native:
            old = native[name]
            origin = scalar[name] if old['seed_id'] is not None else old
            ws = unpack(origin['source_words'])
            assert row['source_ref'] == ['scalar' if old['seed_id'] is not None else 'finite', name]
            expected_witness = comparison_frame(old['cache'])
            binding = ['source:refuse', 3] if old['cache'] is None else [old['cache']['source_id'], old['cache']['epoch']]
        elif name.startswith('late_'):
            ws = ((0x3f89 if name == 'late_L' else 0x3f8f),) * 128
            assert row['source_ref'] is None and unpack(row['source_words']) == ws
            binding = ['late:nonpower', 0]
            expected_witness = struct.pack('<BHBh', 3, 128, 0, 6) + bytes((9,)) * 128
            x = source(ws[0])
            assert abs(x - F(9, 8)) <= F(1, 16)
            assert grid(x, -3) <= F(1, 16) < grid(x, -2)
            assert fresh((x,), 'e5m2') == -15
        else:
            ws = controls[name]
            assert row['source_ref'] is None and unpack(row['source_words']) == ws
            binding, expected_witness = ['control:' + name, 0], None
        assert row['binding'] == binding
        assert (None if row['witness_frame'] is None else data(row['witness_frame'])) == expected_witness
        assert all(((w >> 7) & 255) != 255 for w in ws)
        assert len(row['frames']) == 3
        frames = tuple(data(s) for s in row['frames'])
        for mode, frame in enumerate(frames):
            assert frame_decode(frame, mode) == ws
        selected = min(range(3), key=lambda mode: (len(frames[mode]), mode))
        assert type(row['selected']) is int and row['selected'] == selected
        result[name] = dict(words=ws, frame=frames[selected], all_frames=frames,
                            binding=binding, selected=selected, witness=expected_witness)
    return result


def profiles(seed):
    result = {}
    for row in seed:
        result[row['id']] = (row['parents'], row['coordinates'], [
            (q['format'], q['scale'], row['epsilon'], q['full']['accepted']) for q in row['queries']])
    for label in ('late_L', 'late_R'):
        result[label + ':singleton'] = ([label], [[0, 0]], [
            ('e5m2', -15, [1, 16], None), ('e5m2', -15, [3, 32], None)])
    assert len(result) == 112
    return result


def nearest(x, name, scale):
    if name in ('e4m3fn', 'e5m2'):
        w = nearest_word(x, name, scale)
        return w, fp8(w, name) * binary(scale)
    ordered = codebook(name)
    normalized = x / binary(scale)
    j = bisect_left(ordered, normalized)
    choices = ordered[max(0, j - 1):min(len(ordered), j + 1)]
    y = min(choices, key=lambda v: (abs(v - normalized), int(v) & 1, int(v) & 255))
    return int(y) & 255, y * binary(scale)


def header_access(frame):
    return set(range(3 if frame[0] == 0 else 6 if frame[0] == 1 else 5))


def add_access(frame, i, touched):
    mode = frame[0]
    if mode == 0:
        touched.update((3 + 2 * i, 4 + 2 * i))
        return
    if mode == 1:
        start, width = 6, frame[3]
    else:
        count = int.from_bytes(frame[3:5], 'little')
        start, width = 5 + 2 * count, (count - 1).bit_length()
    if width:
        lo, hi = i * width // 8, (i * width + width - 1) // 8
        touched.update(range(start + lo, start + hi + 1))
    if mode == 2:
        packed = int.from_bytes(frame[start:], 'little')
        index = (packed >> (i * width)) % 2 ** width
        touched.update((5 + 2 * index, 6 + 2 * index))


def query_oracle(groups, coords, name, scale, epsilon):
    touched = [header_access(g['frame']) for g in groups]
    memo, payload, output_values = {}, [], []
    for parent, i in coords:
        g = groups[parent]
        add_access(g['frame'], i, touched[parent])
        raw = g['words'][i]
        if raw not in memo:
            w, y = nearest(source(raw), name, scale)
            if abs(y - source(raw)) > epsilon:
                return False, None, None, tuple(tuple(sorted(s)) for s in touched), len(memo) + 1
            memo[raw] = w, y
        w, y = memo[raw]
        payload.append(w)
        output_values.append(y)
    xs = tuple(source(groups[g]['words'][i]) for g, i in coords)
    errors = tuple(abs(y - x) for y, x in zip(output_values, xs, strict=True))
    return True, bytes(payload), errors, tuple(tuple(sorted(s)) for s in touched), len(memo)


def check_views(rows, caches, seed, errors, accesses, stream=None):
    expected = profiles(seed)
    assert len(rows) == 112 and [r['id'] for r in rows] == list(expected)
    totals = dict(profiles=112, queries=0, accepted=0, decoded_words=0, decisions=0, logical_bytes_read=0)
    used_errors, used_accesses = set(), set()
    for row in rows:
        names, coords, options = expected[row['id']]
        assert row['parents'] == names and row['coordinates'] == coords
        assert len(row['queries']) == len(options)
        groups = [caches[name] for name in names]
        independent = []
        for q, (name, scale, tolerance, preserved) in zip(row['queries'], options, strict=True):
            assert (q['format'], q['scale'], q['epsilon'], q['preserved_truth']) == (name, scale, tolerance, preserved)
            epsilon = rational(tolerance)
            accepted, payload, vector, touched, decisions = query_oracle(groups, coords, name, scale, epsilon)
            assert q['accepted'] is accepted
            if preserved is not None:
                assert accepted is preserved
            identifier = q['access_id']
            assert type(identifier) is int and 0 <= identifier < len(accesses)
            assert tuple(tuple(s) for s in accesses[identifier]) == touched
            used_accesses.add(identifier)
            assert q['decoded_words'] == q['decisions'] == decisions
            if accepted:
                assert data(q['payload']) == payload
                eid = q['error_id']
                assert type(eid) is int and 0 <= eid < len(errors)
                assert tuple(map(rational, errors[eid])) == vector and max(vector) <= epsilon
                used_errors.add(eid)
            else:
                assert 'payload' not in q and 'error_id' not in q
                eid = None
            totals['queries'] += 1
            totals['accepted'] += accepted
            totals['decoded_words'] += decisions
            totals['decisions'] += decisions
            totals['logical_bytes_read'] += sum(map(len, touched))
            independent.append([name, scale, tolerance, accepted,
                None if payload is None else base64.b64encode(payload).decode(), eid, identifier, decisions])
        if stream is not None:
            stream.write(json.dumps(dict(id=row['id'], queries=independent), separators=(',', ':')) + '\n')
            stream.flush()
    assert used_errors == set(range(len(errors))) and used_accesses == set(range(len(accesses)))
    assert len(set(tuple(map(rational, v)) for v in errors)) == len(errors)
    assert len(set(tuple(tuple(s) for s in v) for v in accesses)) == len(accesses)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    folder = parser.parse_args().directory
    seeds = []
    for path, digest in SEEDS.items():
        raw = (ROOT / path).read_bytes()
        assert sha256(raw).hexdigest() == digest
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            seeds.append((json.loads(archive.read('native.json')), None if 'scalar-witnesses' in path else
                          [json.loads(line) for line in archive.read('views.jsonl').splitlines()]))
    (scalar_rows, _), (native_rows, seed_views) = seeds
    cache_rows = json.loads((folder / 'caches.json').read_text())
    caches = check_caches(cache_rows, scalar_rows, native_rows)
    rows = [json.loads(line) for line in (folder / 'views.jsonl').read_text().splitlines()]
    errors = json.loads((folder / 'errors.json').read_text())
    accesses = json.loads((folder / 'accesses.json').read_text())
    with (folder / 'view-oracle.jsonl').open('w') as stream:
        result = check_views(rows, caches, seed_views, errors, accesses, stream)
    controls = json.loads((folder / 'controls.json').read_text())
    assert controls == dict(late_fixed_witnesses_identical=True,
        codec_modes=dict(codec_raw=0, codec_prefix=1, codec_palette=2),
        shared_descriptors_and_allocation_excluded=True, byte_minimization_not_energy=True)
    left = next(r for r in rows if r['id'] == 'late_L:singleton')
    right = next(r for r in rows if r['id'] == 'late_R:singleton')
    assert [q['accepted'] for q in left['queries']] == [False, True]
    assert [q['accepted'] for q in right['queries']] == [False, False]
    report = json.loads((folder / 'report.json').read_text())
    assert (report['source_caches'], report['original_native_fixtures'], report['late_counter_sources'],
            report['codec_controls']) == (27, 22, 2, 3)
    assert result['queries'] == 2751 and all(report[k] == v for k, v in result.items())
    assert report['seeds'] == SEEDS and report['hardware_or_neural_prevalence_claim'] is False
    assert report['error_vectors'] == len(errors) and report['access_sets'] == len(accesses)
    assert set(report['frame_sizes']) == set(caches)
    for name, sizes in report['frame_sizes'].items():
        c = caches[name]
        assert sizes == dict(frame_bytes=list(map(len, c['all_frames'])), selected=c['selected'],
            source_words=len(c['words']), witness_frame_bytes=None if c['witness'] is None else len(c['witness']))
    for path, digest in report['source_files'].items():
        assert sha256((ROOT / path).read_bytes()).hexdigest() == digest
    compared = [c for c in caches.values() if c['witness'] is not None]
    assert len(compared) == 23 and all(len(c['frame']) < len(c['witness']) for c in compared)
    rejected = []
    for label in ('packed_frame', 'selected_mode', 'missing_view', 'target_payload', 'error_vector', 'byte_access'):
        try:
            if label in ('packed_frame', 'selected_mode'):
                bad = deepcopy(cache_rows)
                if label == 'packed_frame':
                    raw = bytearray(data(bad[0]['frames'][1]))
                    raw[-1] ^= 1
                    bad[0]['frames'][1] = base64.b64encode(raw).decode()
                else:
                    bad[0]['selected'] = (bad[0]['selected'] + 1) % 3
                check_caches(bad, scalar_rows, native_rows)
            elif label == 'missing_view':
                check_views(rows[:-1], caches, seed_views, errors, accesses)
            else:
                bad, bad_errors, bad_accesses = deepcopy(rows), deepcopy(errors), deepcopy(accesses)
                q = next(q for r in bad for q in r['queries'] if q['accepted'])
                if label == 'target_payload':
                    raw = bytearray(data(q['payload']))
                    raw[0] ^= 1
                    q['payload'] = base64.b64encode(raw).decode()
                elif label == 'error_vector':
                    e = bad_errors[q['error_id']][0]
                    e[0] += e[1]
                else:
                    bad_accesses[q['access_id']][0].remove(0)
                check_views(bad, caches, seed_views, bad_errors, bad_accesses)
        except (AssertionError, KeyError, ValueError):
            rejected.append(label)
        else:
            raise AssertionError('undetected evidence corruption: ' + label)
    audit = dict(status='passed', source_caches=27, **result, compared_witness_caches=23,
        exact_source_frames_smaller=23, late_budget_collision_verified=True,
        error_vectors=len(errors), access_sets=len(accesses), corruptions_rejected=rejected,
        physical_transactions_or_energy_tested=False, neural_prevalence_tested=False)
    (folder / 'audit.json').write_text(json.dumps(audit, separators=(',', ':')) + '\n')
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    main()
