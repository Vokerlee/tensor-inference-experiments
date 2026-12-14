"""Matched lossless-source controls on preserved finite-query inputs."""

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

from finite_native_cache import prepare as witness_prepare, value, source_value
from floating_observations import power
from lossless_source_cache import QueryRefused, frames, prepare, query
from scalar_witnesses import encode

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {
    'reports/statistics/2026-12-14-scalar-witnesses/evidence.zip':
        'e050f80f3e9bf688ad1ad93cd56c39e67029a9264ebe4c03bfa261008cdd3740',
    'reports/statistics/2026-12-14-finite-native-cache/evidence.zip':
        '8794308ad70afb1b3ae6a763d56afb9bcd07ec33b314e0e6e3db8c377637bdff',
}
FILES = [
    'scripts/lossless_source_cache.py', 'scripts/probe_lossless_source_cache.py',
    'scripts/audit_lossless_source_cache.py', 'tests/test_lossless_source_cache.py',
    '.github/workflows/lossless-source-cache.yml', 'scripts/finite_native_cache.py',
    'scripts/scalar_witnesses.py', 'scripts/safe_retargeting.py',
    'scripts/floating_observations.py', 'scripts/audit_floating_observations.py',
    'scripts/audit_safe_retargeting.py', 'scripts/research_log_capsule.py', *SEEDS,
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


def seed_data():
    results = []
    for path, digest in SEEDS.items():
        raw = (ROOT / path).read_bytes()
        assert sha256(raw).hexdigest() == digest
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            native = json.loads(archive.read('native.json'))
            views = None if 'scalar-witnesses' in path else [
                json.loads(line) for line in archive.read('views.jsonl').splitlines()]
            results.append((native, views))
    return results


def unpack(s):
    raw = base64.b64decode(s, validate=True)
    return tuple(w[0] for w in struct.iter_unpack('<H', raw))


def witness_frame(cache):
    if cache is None:
        return None
    payload, side = (base64.b64decode(cache[key]) for key in ('payload', 'exceptions'))
    fmt = ('e4m3fn', 'e5m2').index(cache['format'])
    return struct.pack('<BHBh', 3, len(payload), fmt, cache['scale']) + payload + side


def source_records(scalar_rows, native_rows):
    old = {r['id']: r for r in scalar_rows}
    for row in native_rows:
        name = row['id']
        origin = old[name] if row['seed_id'] is not None else row
        ws = unpack(origin['source_words'])
        binding = (('source:refuse', 3) if row['cache'] is None else
                   (row['cache']['source_id'], row['cache']['epoch']))
        yield dict(id=name, source_ref=['scalar' if row['seed_id'] is not None else 'finite', name],
                   binding=binding, witness_frame=witness_frame(row['cache'])), ws
    for label, raw in (('late_L', 0x3f89), ('late_R', 0x3f8f)):
        ws = (raw,) * 128
        native = witness_prepare(encode(ws, F(1, 16), source_id='late:nonpower'), ws)
        yield dict(id=label, source_ref=None, source_words=struct.pack('<128H', *ws),
                   binding=('late:nonpower', 0), witness_frame=witness_frame(encoded(asdict(native)))), ws
    for label, ws in (
            ('codec_raw', (0x0001, 0x3f81, 0xbf82, 0x7f7f)),
            ('codec_prefix', (0x3f80, 0x3f81, 0x3f82, 0x3f83) * 32),
            ('codec_palette', (0x3f80, 0xbf80) * 64)):
        yield dict(id=label, source_ref=None, source_words=struct.pack('<' + 'H' * len(ws), *ws),
                   binding=('control:' + label, 0), witness_frame=None), ws


class Pool:
    def __init__(self):
        self.values, self.ids = [], {}

    def intern(self, value):
        if value not in self.ids:
            self.ids[value] = len(self.values)
            self.values.append(value)
        return self.ids[value]


def profiles(seed_views):
    for row in seed_views:
        yield dict(id=row['id'], parents=row['parents'], coordinates=row['coordinates'],
                   queries=[dict(format=q['format'], scale=q['scale'], epsilon=row['epsilon'],
                                 preserved_truth=q['full']['accepted']) for q in row['queries']])
    for label in ('late_L', 'late_R'):
        yield dict(id=label + ':singleton', parents=[label], coordinates=[[0, 0]],
                   queries=[dict(format='e5m2', scale=-15, epsilon=encoded(epsilon),
                                 preserved_truth=None) for epsilon in (F(1, 16), F(3, 32))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    (scalar_rows, _), (native_rows, seed_views) = seed_data()
    records, caches, originals = [], {}, {}
    for row, ws in source_records(scalar_rows, native_rows):
        identity, epoch = row['binding']
        state = prepare(ws, source_id=identity, epoch=epoch)
        row.update(frames=frames(ws), selected=state.frame[0])
        records.append(row)
        caches[row['id']], originals[row['id']] = state, ws
    assert len(records) == 27
    dump(output / 'caches.json', records)
    errors, accesses = Pool(), Pool()
    totals = dict(profiles=0, queries=0, accepted=0, decoded_words=0, decisions=0, logical_bytes_read=0)
    with (output / 'views.jsonl').open('w') as stream:
        for profile in profiles(seed_views):
            names = profile['parents']
            groups = tuple(caches[name] for name in names)
            bindings = tuple((g.source_id, g.epoch) for g in groups)
            coords = tuple(map(tuple, profile['coordinates']))
            xs = tuple(source_value(originals[names[g]][i]) for g, i in coords)
            answers = []
            for target in profile['queries']:
                name, scale, epsilon = target['format'], target['scale'], F(*target['epsilon'])
                try:
                    result = query(groups, coords, name, scale, epsilon=epsilon, expected_bindings=bindings)
                    trace = result.trace
                    ys = tuple(value(w, name) * power(scale) for w in result.payload)
                    vector = tuple(abs(y - x) for y, x in zip(ys, xs, strict=True))
                    record = dict(accepted=True, payload=result.payload, error_id=errors.intern(vector))
                    totals['accepted'] += 1
                except QueryRefused as refused:
                    trace = refused.trace
                    record = dict(accepted=False)
                record.update(target, access_id=accesses.intern(trace.accesses),
                              decoded_words=trace.decoded_words, decisions=trace.decisions)
                totals['queries'] += 1
                totals['decoded_words'] += trace.decoded_words
                totals['decisions'] += trace.decisions
                totals['logical_bytes_read'] += sum(map(len, trace.accesses))
                answers.append(record)
            totals['profiles'] += 1
            stream.write(json.dumps(encoded(dict(id=profile['id'], parents=names,
                coordinates=coords, queries=answers)), separators=(',', ':')) + '\n')
            stream.flush()
    dump(output / 'errors.json', errors.values)
    dump(output / 'accesses.json', accesses.values)
    sizes = {r['id']: dict(frame_bytes=[len(x) for x in r['frames']],
                          selected=r['selected'], source_words=len(originals[r['id']]),
                          witness_frame_bytes=None if r['witness_frame'] is None else len(r['witness_frame']))
             for r in records}
    controls = dict(late_fixed_witnesses_identical=records[22]['witness_frame'] == records[23]['witness_frame'],
        codec_modes={name: caches[name].frame[0] for name in ('codec_raw', 'codec_prefix', 'codec_palette')},
        shared_descriptors_and_allocation_excluded=True, byte_minimization_not_energy=True)
    dump(output / 'controls.json', controls)
    report = dict(source_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        source_files={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
        seeds=SEEDS, source_caches=27, original_native_fixtures=22, late_counter_sources=2,
        codec_controls=3, **totals, error_vectors=len(errors.values), access_sets=len(accesses.values),
        frame_sizes=sizes, hardware_or_neural_prevalence_claim=False)
    dump(output / 'report.json', report)
    print(json.dumps(encoded(report)), flush=True)


if __name__ == '__main__':
    main()
