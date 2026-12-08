"""PRIVATE source-only cost gate; existing clipping/correction, not a new identity."""
from collections import Counter, OrderedDict
import gzip
import hashlib
import json
from math import ceil
from pathlib import Path
import sys

import numpy as np
import torch

from array_evidence_audit import digest
from coherent46_receiver import _encode
from complex_winograd import scheme
from experiment_evidence import source_provenance, save_report
from numpy_archive_prefix import read_prefix
from one_sided_post_precision import encode_limit

root = Path.cwd()
torch.set_num_threads(2)
parent_path = root / 'reports/statistics/2026-12-08-activation-precision-headroom/results/activation-precision-headroom-private-20261208/report.json.gz'
parent = json.loads(gzip.decompress(parent_path.read_bytes()))
assert parent['status'] == 'complete'
sources = sorted({Path(m.__file__).name for m in tuple(sys.modules.values()) if getattr(m, '__file__', None) and Path(m.__file__).resolve().parent == root / 'scripts'})
folder = root / 'results/packed-source-sparse-correction-gate-private-20261208'
report = dict(status='running', **source_provenance(root, sources), prototype_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), parent_report_sha256=digest(parent_path), operators=[], limitations=[
    'Known exact clipping plus sparse residual-W-row correction. Source-only gate on prepared packing-eligible complex orbits from three saved operator captures, up to64 leading captured regions. No new quantization identity or novelty claim.',
    'No weights are loaded and no receiving GEMM is run. Existing hash-bound prepared admission supplies two live component weight contexts in every N panel; source-code masks and declared physical row-gather byte counts are measured/replayed.',
    'Exact original A8 codes would be reconstructed before original scaling. Body is clipped on the SAME grid, not requantized; source errors and task quality do not change under exact bounded correction. This gate does not implement a whole receiver, codec, banks or correction service.',
    'Compact source RAW excludes padding and already-zero rows. Concrete candidates add4B header plus2B index/residual per correction and align to32/64B. An unaligned zero-extra-header case is an optimistic lower bound, not a format.',
    'Each corrected coordinate needs one128B W8 row per ordinary physical component/N context and two128-lane multiply/add operations. Compare uncached gathers, whole-cohort unique-row lower bound, and finite4-row LRU. The latter reserves512B, resets at context/cohort boundaries and is a declared cache model, not physical access proof.',
    'Input array interface is still256B and output128FP32; compressed cache bytes do not reduce physical vectors or prove INT4/INT6 multiplier energy. No extra learned or receiving GEMM is proposed. All observers, packet queues, routing, decode, ports and energy still require pricing.',
    'NPZ container hash is verified separately. Prefix loader validates headers/size and reads only requested rows; it does not claim whole-member CRC validation. No new model/capture/output array archive.',
])
folder.mkdir(exist_ok=False)
save_report(folder / 'report.json', report)


def align(size, burst):
    return size if not burst else ceil(size / burst) * burst


def policy(codes, bits, cap, burst, cohort, consumers):
    width = codes.shape[1]
    active = np.any(codes, axis=1)
    degree = np.count_nonzero(np.abs(codes.astype(np.int16)) > (1 << (bits - 1)) - 1, axis=1)
    count = Counter(source_rows=len(codes), active_source_rows=int(active.sum()), degree_eligible_rows=int(np.count_nonzero(active & (degree <= cap))))
    escapes = []
    for row, live in enumerate(active):
        coords = np.flatnonzero(np.abs(codes[row].astype(np.int16)) > (1 << (bits - 1)) - 1).tolist()
        raw = width if live else 0
        encoded = align(ceil(width * bits / 8) + (4 if burst else 0) + 2 * len(coords), burst)
        selected = bool(live and len(coords) <= cap and encoded < raw)
        count['raw_source_bytes'] += raw
        count['selected_source_rows'] += int(selected)
        count['coded_source_bytes'] += encoded if selected else raw
        escapes.append(coords if selected else [])
    for first in range(0, len(codes), cohort):
        events = [coord for row in escapes[first:first + cohort] for coord in row]
        cache, misses = OrderedDict(), 0
        for coord in events:
            if coord in cache:
                cache.move_to_end(coord)
            else:
                misses += 1
                if len(cache) == 4:
                    cache.popitem(last=False)
                cache[coord] = None
        count['correction_coordinates'] += len(events)
        count['uncached_weight_row_bytes'] += len(events) * consumers * 128
        count['unique_weight_row_lower_bound_bytes'] += len(set(events)) * consumers * 128
        count['lru4_weight_row_bytes'] += misses * consumers * 128
        count['correction_vector_operations'] += 2 * len(events) * consumers
    count['source_bytes_saved'] = count['raw_source_bytes'] - count['coded_source_bytes']
    return dict(count)


for original in parent['operators']:
    if not original['selected_orbits']:
        continue
    path = root / original['source_arrays']
    assert digest(path) == original['source_arrays_sha256']
    patches, prefix = read_prefix(path, 'patches', 4)
    rows = min(64, prefix['full_shape'][0])
    if rows != 4:
        patches, prefix = read_prefix(path, 'patches', rows)
    maps = scheme()
    source = ((maps.input @ torch.from_numpy(patches).to(torch.complex64) @ maps.input.t()).permute(2, 3, 0, 1).contiguous().numpy())
    outputs = original['cases']['current8']['output']['shape'][1]
    consumers = 2 * ceil(outputs / 128)
    record = dict(capture=original['capture'], layer=original['layer'], source_arrays=original['source_arrays'], source_arrays_sha256=original['source_arrays_sha256'], prefix=prefix, output_channels=outputs, physical_weight_contexts_per_source=consumers, families=[])
    for first, i, j in original['selected_orbits']:
        values = source[i, j, :, first:first + 256]
        old, _, _ = _encode(values, 'sum-aware', False, sign=-1)
        current = np.concatenate(old[:2], axis=-1)
        full = encode_limit(np.concatenate((values.real, values.imag), axis=1), 127).codes.astype(np.int8)
        for label, codes in (('current8', current), ('component8', full)):
            family = dict(channel_start=first, coordinate=[i, j], source_grid=label, width=codes.shape[1], rows=len(codes), policies=[])
            family['degree_histograms'] = {str(bits): np.bincount(np.count_nonzero(np.abs(codes.astype(np.int16)) > (1 << (bits - 1)) - 1, axis=1), minlength=codes.shape[1] + 1).tolist() for bits in (4, 6)}
            for bits in (4, 6):
                for cap in (1, 2, 4, 8):
                    for burst in (0, 32, 64):
                        for cohort in (4, 16, 64):
                            family['policies'].append(dict(bits=bits, cap=cap, alignment=burst, cohort=cohort, work=policy(codes, bits, cap, burst, cohort, consumers)))
            record['families'].append(family)
    report['operators'].append(record)
    save_report(folder / 'report.json', report)
    print('SPARSE_CORRECTION_SOURCE', original['capture'], original['layer'], prefix, flush=True)
    del source, patches
assert len(report['operators']) == 3
totals = {}
for operator in report['operators']:
    for family in operator['families']:
        for item in family['policies']:
            key = f"{family['source_grid']}:b{item['bits']}:cap{item['cap']}:a{item['alignment']}:R{item['cohort']}"
            totals.setdefault(key, Counter()).update(item['work'])
report.update(status='complete', totals={key: dict(value) for key, value in totals.items()})
save_report(folder / 'report.json', report)
for key, value in report['totals'].items():
    if ':cap4:a32:R16' in key or ':cap8:a0:R64' in key:
        print('SPARSE_CORRECTION_GATE', key, value, flush=True)
