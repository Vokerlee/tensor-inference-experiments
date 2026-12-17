"""Measure the information and arithmetic price of source moments before Wan contractions."""

import argparse
import gzip
from hashlib import sha256
from itertools import chain, combinations
import json
from math import sqrt
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np

from audit_wan_normalized_contrast import (DIVISORS, EPSILON, FORMATS, bound_results, code_source,
                                         prepared_filters, product_vector, routes, spectral)
from contrast_operand_lowering import INPUT, flatten, transform
from learned_temporal_contrast_lowering import common_shift
from learned_wan_receiver_admission import PROTOCOL, files, wan_sources
from source_moment_bounds import bounds, controls, coordinate_radius_floor, join_maps, preferred_pair, prepare


PRIOR = Path(__file__).resolve().parents[1] / 'reports/statistics/2026-12-17-wan-normalized-contrast'
METHODS = ('marginal', 'joint', 'fixed-pairs', 'all-pairs')


def previous_rows():
    payload = (PRIOR / 'evidence.zip').read_bytes()
    index = json.loads((PRIOR / 'index.json').read_text())
    member, = [item for item in index['files'] if item['archive'] == 'evidence.zip']
    assert len(payload) == member['bytes'] and sha256(payload).hexdigest() == member['sha256']
    with ZipFile(PRIOR / 'evidence.zip') as archive:
        report = json.loads(gzip.decompress(archive.read('report.json.gz')))
    assert report['protocol'] == sha256(PROTOCOL.read_bytes()).hexdigest()
    return {row['call']: row for row in report['records']}


def study():
    prior = previous_rows()
    spec = json.loads(PROTOCOL.read_bytes())
    frozen = files(spec)
    captured = gzip.decompress(frozen[spec['capture'] + '/report.json.gz'])
    capture = json.loads(captured)
    coefficients = json.loads(gzip.decompress(frozen[spec['weights'] + '/report.json.gz']))
    assert coefficients['capture_sha256'] == sha256(captured).hexdigest()
    cases = []
    for layer in sorted({layer for layer, _ in spec['pairs']}):
        static = coefficients['layers'][layer]
        weight_path = spec['weights'] + '/' + static['file']
        assert sha256(frozen[weight_path]).hexdigest() == static['sha256']
        for route, branch_maps in routes(prepared_filters(frozen[weight_path], spec['outputs'])).items():
            maps = join_maps(*branch_maps)
            cache = {}
            plans = tuple(prepare(readout, lambda a: spectral(a, cache)) for readout in maps)
            fixed_edges = {preferred_pair(plan) for plan in plans} - {None}
            del cache
            for index, (layer_id, call) in enumerate(spec['pairs']):
                if layer_id != layer:
                    continue
                case = capture['calls'][call]
                source_path = spec['capture'] + '/' + case['arrays']
                assert case['layer'] == static['layer'] and sha256(frozen[source_path]).hexdigest() == case['arrays_sha256']
                point = spec['positions'][index % len(spec['positions'])]
                pair, where, frames = next(wan_sources(frozen[source_path], (point,)))
                assert (layer, pair, where) == tuple(prior[call][key] for key in ('layer', 'pair', 'position'))
                shift = common_shift(chain.from_iterable(chain.from_iterable(frames)))
                raw = tuple(flatten(tuple(v >> shift for v in tap) for tap in frame) for frame in frames)
                terms = raw if route == 'implicit-im2col' else transform(INPUT, raw)
                unit = max(1., float(max(abs(v) for row in raw for v in row)))
                vectors = np.asarray(terms, dtype=np.float64) / unit
                for fmt in FORMATS:
                    old = prior[call]['results'][route][fmt]
                    encoding = [code_source(term, fmt) for term in terms]
                    codes = np.array([np.ldexp(np.asarray(row, dtype=float), -exp) / unit
                                      for row, exp in encoding])
                    residuals = vectors - codes
                    gram = residuals @ residuals.T
                    observed = {edge: gram[edge] for edge in combinations(range(len(residuals)), 2)}
                    np.testing.assert_allclose(np.sqrt(np.diag(gram)), old['source_radii'], rtol=2e-12)
                    readouts = []
                    for i, (plan, readout) in enumerate(zip(plans, maps, strict=True)):
                        marginal, joint, fixed = bounds(plan, np.diag(gram), {edge: observed[edge] for edge in fixed_edges})
                        _, _, full = bounds(plan, np.diag(gram), observed)
                        actual = old['true_radii'][i]
                        assert actual <= full * (1 + 1e-10) + 1e-12
                        assert full <= fixed <= joint <= marginal
                        readouts.append((marginal, joint, fixed, full))
                    norm_floor = coordinate_radius_floor(maps[3], gram)
                    assert norm_floor <= readouts[3][-1] * (1 + 1e-10) + 1e-12
                    y = tuple(product_vector(branch, codes) for branch in branch_maps)
                    results = {}
                    for name, budgets in zip(METHODS, zip(*readouts, strict=True), strict=True):
                        a, b, c, d = (value * (1 + 1e-11) for value in budgets)
                        candidates = a, b, min(c, (a + b) / 2), min(d, a + b)
                        measured = bound_results(y, candidates, old)
                        assert all(result['cap'] + 1e-9 >= old['error'] for result in measured.values())
                        assert all(k in old['realized'] for k in measured['shared']['passes'])
                        results[name] = dict(radii=candidates, **measured['shared'])
                    np.testing.assert_allclose(results['marginal']['radii'], old['before_norm'], rtol=2e-12)
                    np.testing.assert_allclose(results['marginal']['cap'], old['observed']['shared']['cap'], rtol=2e-12)
                    assert results['marginal']['passes'] == old['observed']['shared']['passes']
                    width = residuals.shape[1]
                    cases.append(dict(layer=layer, call=call, route=route, code=fmt, source_width=width,
                                      moments=gram.tolist(), fixed_edges=sorted(fixed_edges),
                                      products={"fixed-pairs": len(fixed_edges)*width, "all-pairs": len(observed)*width},
                                      actual_differential=old['true_radii'][-1], orientation_floor=norm_floor,
                                      actual_normalized=old['error'], realized=old['realized'], results=results))
    assert len(cases) == 48
    return cases


def show(rows):
    for route in sorted({row['route'] for row in rows}):
        for fmt in FORMATS:
            bucket = [row for row in rows if row['route'] == route and row['code'] == fmt]
            for method in METHODS:
                group = [row['results'][method] for row in bucket]
                gains = [item['radii'][-1]/row['results']['marginal']['radii'][-1]
                         for row, item in zip(bucket, group, strict=True)]
                hits = [sum(k in item['passes'] for item in group) for k in DIVISORS]
                print(route, fmt, method, round(median(gains), 4), hits, flush=True)
            print(route, fmt, 'floor/actual', median(row['orientation_floor']/row['actual_differential']
                                                     for row in bucket), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checked = controls()
    rows = study()
    show(rows)
    args.output.resolve().relative_to(Path.cwd() / 'results')
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'report.json.gz').write_bytes(
        gzip.compress(json.dumps(dict(records=rows, controls=checked), allow_nan=False).encode(), mtime=0))
    print(f'Validated {checked} controls and {len(rows)} matched source-moment decisions.', flush=True)


if __name__ == '__main__':
    main()
