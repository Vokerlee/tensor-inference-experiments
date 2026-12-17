"""Compare conditioned error intervals and finite witnesses at a shared source cut."""

import argparse
import gzip
from hashlib import sha256
from itertools import chain
import json
from math import sqrt
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np

from audit_wan_normalized_contrast import FORMATS, code_source, prepared_filters, routes
from audit_wan_source_moments import PACKET_WIDTH, contrast_error
from contrast_operand_lowering import INPUT, flatten, quantize, transform
from learned_column_observer_inputs import PROTOCOL as GEMM_PROTOCOL, captured
from learned_temporal_contrast_lowering import common_shift
from learned_wan_receiver_admission import PROTOCOL, files, wan_sources
from packet_permutation_orbit import (balanced_controls, conditioned_interval, controls, extremes, groups,
                                      reduction_price, refine)


ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / 'reports/statistics/2026-12-17-wan-source-moments'
LAYOUTS = ((1, 'contiguous'), (4, 'contiguous'), (4, 'weighted'), (4, 'balanced'))
DIVISORS = (8, 16, 32, 64)


def frozen_rows():
    index = json.loads((PRIOR / 'index.json').read_bytes())
    payload = (PRIOR / 'evidence.zip').read_bytes()
    entry, = [item for item in index['files'] if item['archive'] == 'evidence.zip']
    assert (len(payload), sha256(payload).hexdigest()) == (entry['bytes'], entry['sha256'])
    with ZipFile(PRIOR / 'evidence.zip') as archive:
        report = json.loads(gzip.decompress(archive.read('report.json.gz')))
    return {(r['call'], r['route'], r['code']): r for r in report['records']}


def apply_encoder(terms, fmt, unit):
    result = [code_source(term, fmt) for term in terms]
    return np.array([np.ldexp(np.asarray(row, dtype=float), -e)/unit for row, e in result])


def prepare_layouts(maps):
    channel = int(np.argmax(np.sum(maps*maps, axis=(0, 2))))
    direction = maps[:, channel, :]
    return channel, direction, [(parts, layout, groups(direction, PACKET_WIDTH, parts, layout))
                                for parts, layout in LAYOUTS]


def witness_rows(vectors, codes, encode_permutation, error_at_receiver, layout_plan, **context):
    original_error, original_ref = error_at_receiver(vectors, codes)
    active = [k for k in DIVISORS if original_ref > 0 and k*original_error <= original_ref]
    channel, direction, plans = layout_plan
    residuals = vectors-codes
    original_scalar = float(np.sum(direction*residuals))
    answer = {}
    for count, layout, labels in plans:
        prepared, independent = conditioned_interval(direction, residuals, labels)
        la = {}
        for mode, constraints in [('group-tuples', labels), ('same-codes', refine(labels, codes))]:
            witnesses = []
            for scalar, order in extremes(direction, residuals, constraints):
                assert prepared[0]-1e-10 <= scalar <= prepared[1]+1e-10
                np.testing.assert_array_equal(constraints, constraints[order])
                np.testing.assert_array_equal(np.sort(order), np.arange(len(order)))
                actual, decoded = encode_permutation(order)
                np.testing.assert_array_equal(actual, vectors[:, order])
                np.testing.assert_array_equal(decoded, codes[:, order])
                if mode == 'same-codes':
                    np.testing.assert_array_equal(decoded, codes)
                error, ref = error_at_receiver(actual, decoded)
                witnesses.append(dict(scalar=scalar, error=error, reference=ref,
                                      order_sha256=sha256(order.astype('<i4').tobytes()).hexdigest(),
                                      realizes=[k for k in DIVISORS if ref > 0 and error*k <= ref]))
            a, b = [item['scalar'] for item in witnesses]
            assert a-1e-10 <= original_scalar <= b+1e-10
            la[mode] = dict(width=b-a, extrema=witnesses,
                            flipped=[k for k in active if any(k not in item['realizes'] for item in witnesses)],
                            movable=int(np.sum(np.bincount(constraints)[constraints] > 1)))
        assert la['same-codes']['width'] <= la['group-tuples']['width']+1e-10
        answer[f'{layout}/{count}'] = dict(interval=prepared, independent_interval=independent, **la,
                                          price=reduction_price(labels, len(vectors), count, layout))
    return dict(channel=channel, base_scalar=original_scalar, base_error=original_error,
                base_reference=original_ref, realized=active, results=answer)


def wan_results(measure=witness_rows):
    expected = frozen_rows()
    spec = json.loads(PROTOCOL.read_bytes())
    frozen = files(spec)
    raw_capture = gzip.decompress(frozen[spec['capture'] + '/report.json.gz'])
    capture = json.loads(raw_capture)
    weights = json.loads(gzip.decompress(frozen[spec['weights'] + '/report.json.gz']))
    assert weights['capture_sha256'] == sha256(raw_capture).hexdigest()
    for layer in sorted({layer for layer, _ in spec['pairs']}):
        prepared = weights['layers'][layer]
        weight_path = spec['weights'] + '/' + prepared['file']
        assert sha256(frozen[weight_path]).hexdigest() == prepared['sha256']
        for name, branches in routes(prepared_filters(frozen[weight_path], spec['outputs'])).items():
            differential = np.stack([b-a for a, b in zip(*branches, strict=True)])
            plan = prepare_layouts(differential)
            for index, (layer_id, call) in enumerate(spec['pairs']):
                if layer_id != layer:
                    continue
                tracked = capture['calls'][call]
                source_path = spec['capture'] + '/' + tracked['arrays']
                assert tracked['layer'] == prepared['layer'] and sha256(frozen[source_path]).hexdigest() == tracked['arrays_sha256']
                point = spec['positions'][index % len(spec['positions'])]
                _, _, frames = next(wan_sources(frozen[source_path], (point,)))
                shift = common_shift(chain.from_iterable(chain.from_iterable(frames)))
                raw = tuple(flatten(tuple(v >> shift for v in tap) for tap in frame) for frame in frames)
                unit = max(1., float(max(abs(v) for row in raw for v in row)))
                for fmt in FORMATS:
                    def run(order):
                        ordered = tuple(tuple(raw_frame[k] for k in order) for raw_frame in raw)
                        terms = ordered if name == 'implicit-im2col' else transform(INPUT, ordered)
                        return np.asarray(terms, dtype=np.float64) / unit, apply_encoder(terms, fmt, unit)

                    vectors, coded = run(range(differential.shape[-1]))
                    result = measure(vectors, coded, run, lambda a, b: contrast_error(branches, a, b), plan,
                                     raw=raw, unit=unit, route=name, fmt=fmt, maps=branches, source_shift=shift)
                    old = expected[call, name, fmt]
                    np.testing.assert_allclose([result['base_error'], result['base_reference']],
                                               [old['actual_normalized'], old['actual_reference']], rtol=2e-11)
                    assert result['realized'] == old['realized']
                    yield dict(domain='wan-rmsnorm-contrast', identity=call, route=name, format=fmt, **result)


def gemm_results(measure=witness_rows, formats=('int4', 'int8')):
    spec = json.loads(GEMM_PROTOCOL.read_bytes())
    weights, inputs, bias, _, keys = captured(spec, return_source_exponent=True)
    decoded = np.array([flatten(quantize(row[i:i+PACKET_WIDTH], 8)
                                for i in range(0, len(row), PACKET_WIDTH)) for row in weights], dtype=float)
    scale = np.max(abs(decoded))
    matrix = decoded/scale
    plan = prepare_layouts(matrix[None, :, :])
    for index, row in zip(keys['selected'], inputs, strict=True):
        unit = max(1., float(max(map(abs, row))))
        bias_unit = np.asarray(bias, dtype=float)/(unit*scale)

        def relu_error(a, b):
            xa, xb = [np.maximum(matrix @ x[0] + bias_unit, 0) for x in (a, b)]
            return float(np.linalg.norm(xb-xa)), float(np.linalg.norm(xa))

        for fmt in formats:
            def run(order):
                packed = [tuple(row[k] for k in order)]
                return np.asarray(packed, dtype=float)/unit, apply_encoder(packed, fmt, unit)

            vectors, coded = run(range(len(row)))
            result = measure(vectors, coded, run, relu_error, plan, raw=(row,), unit=unit,
                             route="gemm", fmt=fmt, maps=((matrix,),), bias=bias_unit, source_shift=keys["source_exponent"]+133)
            yield dict(domain='convnext-affine-relu', identity=index, route='gemm', format=fmt, **result)


def summarize(rows):
    for domain, route, fmt in sorted({(x['domain'], x['route'], x['format']) for x in rows}):
        case = [r for r in rows if (r['domain'], r['route'], r['format']) == (domain, route, fmt)]
        for layout in case[0]['results']:
            for guard in ('group-tuples', 'same-codes'):
                group = [r['results'][layout][guard] for r in case]
                base = [r['results']['contiguous/1']['group-tuples']['width'] for r in case]
                ratio = median(x['width']/b for x, b in zip(group, base, strict=True) if b>0)
                flips = [sum(k in x['flipped'] for x in group) for k in DIVISORS]
                print(domain, route, fmt, layout, guard, round(ratio, 4), flips, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    count, balanced = controls(), balanced_controls()
    cases = list(chain(wan_results(), gemm_results()))
    assert len(cases) == 144
    summarize(cases)
    args.output.resolve().relative_to(ROOT/'results')
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'report.json.gz').write_bytes(gzip.compress(
        json.dumps(dict(records=cases, controls=count, balanced_controls=balanced), allow_nan=False).encode(), mtime=0))
    print(f'Checked {count} small assignments, {balanced} balanced layouts and {len(cases)} captures.', flush=True)


if __name__ == '__main__':
    main()
