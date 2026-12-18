"""Test exact packet energies and joint Gram matrices on matched Wan lowerings."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from audit_wan_joint_temporal_cells import (DIVISORS, captured_cases, disjoint, distance_squared, norm_squared, output_pair,
                                          patches_of, pullback, receive, relative, verify)
from audit_wan_joint_temporal_moments import archived, menu, modeled_candidates, residuals
from contrast_operand_lowering import INPUT, transform
from joint_gram_moves import (apply, controls, disjoint_plan, positional_candidates, profile, stream_positional,
                              stream_swaps, swap_candidates)
from joint_temporal_cells import WIDTH, encode, integer_cells, native_grid, spans
from wan_moment_deadlines import signature


PRIOR = Path('reports/statistics/2026-12-18-wan-joint-temporal-moments')
FAMILIES = ((256, 'swap'), (256, 'position'), (32, 'position'), (256, 'stream-swap'),
            (256, 'stream-position'), (32, 'stream-position'), (32, 'stream-alt-swap'), (32, 'stream-alt-position'))


def moment_archive():
    data = (PRIOR / 'evidence.zip').read_bytes()
    index = json.loads((PRIOR / 'index.json').read_text())
    expected, = [item for item in index['files'] if item['archive'] == 'evidence.zip']
    assert (len(data), sha256(data).hexdigest()) == (expected['bytes'], expected['sha256'])
    with ZipFile(PRIOR / 'evidence.zip') as archive:
        details = json.loads(gzip.decompress(archive.read('report.json.gz')))
    return {(r['call'], r['pair']): r for r in details['records']}, expected['sha256']


def raw_from_patch(raw, coordinates):
    copied = [list(row) for row in raw]
    for i, *values in coordinates:
        for row, value in zip(copied, values, strict=True):
            row[i] = value
    return tuple(tuple(row) for row in copied)


def report_menu(candidates, target):
    return menu({r: [relative(c, target, k) for k in DIVISORS] for r, c in candidates.items()})


def margins(target, candidates):
    lower, upper = norm_squared(target)
    return {r: [*distance_squared(target, c), lower, upper] for r, c in candidates.items()}


def seed_shortlist(code_paths, moment_paths):
    """Use recorded changes of admission to shortlist a near-boundary seed."""
    proposals = []
    for w in moment_paths['witnesses']:
        a = moment_paths['original']['16']
        first = next((p for p in w['samples'] if p['menus']['16'] != a), None)
        if first is not None:
            proposals.append(first['endpoint'])
    for sign in (-1, 1):
        states = [p for p in code_paths['preference_paths'] if p['sign'] == sign]
        for k in (16, 8):
            a = menu(code_paths['original'])[k]
            old = []
            for case in states:
                if menu(case['admission'])[k] != a:
                    proposals.extend((old, case['endpoint']))
                    break
                old = case['endpoint']
    return tuple(dict.fromkeys(tuple(tuple(row) for row in p) for p in proposals if p))


def source_signatures(rows, codes):
    return tuple(zip(*(tuple((q, x < 0 if not q else False) for q, x in zip(code, row, strict=True))
                       for row, (code, _, _) in zip(rows, codes, strict=True)), strict=True))


def build_pool(family, grain, lanes, planes, raw_cells, plane_cells, signatures, native):
    attempted = 0
    result = []
    for start in range(0, len(lanes), grain):
        stop = min(start + grain, len(lanes))
        if family.endswith('swap'):
            stream = (stream_swaps(lanes, signatures, start, stop, '-alt-' in family) if family.startswith('stream-') else
                      swap_candidates(lanes, signatures, start, stop))
        else:
            # Complete among the same-sum pairs in grain 32. For grain 256
            # retain adjacent pairs of sums in two deterministic orders.
            window = None if grain == 32 else 1
            args = lanes, planes, raw_cells, plane_cells, native, start, stop, window
            stream = stream_positional(*args, alternating='-alt-' in family) if family.startswith('stream-') else (
                positional_candidates(*args))
        for move in stream:
            attempted += 1
            if move is not None:
                result.append(move)
    return result, attempted


def histogram(rows, grain):
    return tuple(tuple(sorted(x[start:start + grain])) for x in rows for start in range(0, len(x), grain))


def directions(reference, vectors, candidates, weights, divisor):
    y = [a + b for a, b in reference]
    for route, candidate in candidates.items():
        c = [a + b for a, b in candidate]
        distances = margins(reference, {route: candidate})[route]
        k = min((8, 16), key=lambda d: abs(d**2 * (distances[0] + distances[1]) / (distances[2] + distances[3]) - 1))
        readout = [(k**2 - 1) * a - k**2 * b for a, b in zip(y, c, strict=True)]
        if not any(readout):
            readout[0] = 1
        yield route, k, pullback(weights, vectors, divisor, readout)


def explore(seed, original, encoded, weights, candidates, denominator, exponent, native):
    seed_coords, raw, start_vectors, start_target = seed
    packets = spans(len(raw[0]))
    inputs = raw, transform(INPUT, raw)
    verify(raw, original, encoded, packets, native, 'codes')
    # Pin a retained location of each seed's extremum. The exact value
    # of every packet extremum is also prescribed by the captured input.
    raw_cells, plane_cells = (list(zip(*integer_cells(x, q, packets), strict=True))
                              for x, q in zip(inputs, encoded, strict=True))
    lanes, planes = (list(zip(*row, strict=True)) for row in inputs)
    signatures = list(zip(*(source_signatures(x, q) for x, q in zip(inputs, encoded, strict=True)), strict=True))
    start_residual = tuple(residuals(x, pack) for x, pack in zip(inputs, encoded, strict=True))
    starting = report_menu(candidates, start_target)
    routes = list(directions(start_target, start_vectors, candidates, weights['direct'], denominator))
    evaluated = {raw: start_target}
    outcomes = []
    for grain, family in FAMILIES:
        moves, considered = build_pool(family, grain, lanes, planes, raw_cells, plane_cells, signatures, native)
        positioned = family.endswith('position')
        complete_gram = not family.startswith('stream-')
        base = tuple(profile(x, grain, positioned, complete_gram) for x in inputs)
        base_full = tuple(profile(x, grain, False) for x in inputs)
        base_residual = tuple(profile(x, grain, False, complete_gram) for x in start_residual)
        baseline_hist = tuple(histogram(x, grain) for x in start_residual)
        baseline_alternating = tuple(signature(x, grain, ('alternating',)) for x in inputs)
        path = []
        for route, k, direction in routes:
            # Find a direction which can improve a currently rejected path,
            # and one which can make a passing path fail. Preserve the seed's
            # Gram exactly at every committed prefix of each plan.
            sense = 1 if starting[k] & (1 if route == 'direct' else 2) else -1
            plan = disjoint_plan(moves, direction, sense)
            for count in sorted({max(1, len(plan) // 4), max(1, len(plan) // 2), len(plan)} - {0}):
                if not plan:
                    continue
                end = apply(lanes, plan, count)
                transformed = transform(INPUT, end)
                verify(end, original, encoded, packets, native, 'codes')
                alternate = end, transformed
                assert tuple(profile(x, grain, positioned, complete_gram) for x in alternate) == base
                if '-alt-' in family:
                    assert tuple(signature(x, grain, ('alternating',)) for x in alternate) == baseline_alternating
                same_gram = tuple(profile(x, grain, False) for x in alternate) == base_full
                if family.endswith('swap'):
                    error = tuple(residuals(x, pack) for x, pack in zip(alternate, encoded, strict=True))
                    assert tuple(profile(x, grain, False, complete_gram) for x in error) == base_residual
                    assert tuple(histogram(x, grain) for x in error) == baseline_hist
                if end not in evaluated:
                    evaluated[end] = receive(output_pair(weights['direct'], end, WIDTH // 2, exponent), denominator)
                target = evaluated[end]
                path.append(dict(route=route, directed_budget=k, sense=sense, moves=count,
                                 menus=report_menu(candidates, target), risk=margins(target, candidates), same_gram=same_gram,
                                 disjoint=[disjoint(start_target, target, q) for q in DIVISORS],
                                 endpoint=patches_of(lanes, list(zip(*end, strict=True)))))
        outcomes.append(dict(family=family, grain=grain, considered=considered, valid=len(moves), path=path))
    return dict(seed=seed_coords, start=starting, starting_risk=margins(start_target, candidates), outcomes=outcomes)


def study(meta, captured, weights, scale, code_paths, moment_paths):
    # The denominator of a four-lane reflection is two in source units. Retain
    # native half-unit values when the capture's common lattice permits them.
    expand = int(meta['shift'] > 0)
    unit = 1 << expand
    native = set(native_grid(meta['shift'] - expand))
    raw = tuple(tuple(x * unit for x in row) for row in captured)
    peak = max(1, max(abs(x) for row in raw for x in row))
    denominator = peak << scale
    exponent = -(peak.bit_length() + scale)
    original = raw, transform(INPUT, raw)
    encoded = tuple(encode(x, spans(len(x[0]))) for x in original)
    wide, candidates = modeled_candidates(raw, encoded, weights, denominator, exponent)
    target = receive(wide, denominator)
    assert report_menu(candidates, target) == {int(k): v for k, v in moment_paths['original'].items()}
    choices = []
    for coordinates in seed_shortlist(code_paths, moment_paths):
        scaled = [[i, *(x * unit for x in values)] for i, *values in coordinates]
        changed = raw_from_patch(raw, scaled)
        outputs = output_pair(weights['direct'], changed, WIDTH // 2, exponent)
        receiver = receive(outputs, denominator)
        nearest = min(abs(k*k*(a+b)/(c+d) - 1) for a,b,c,d in margins(receiver, candidates).values() for k in (8, 16))
        choices.append((nearest, (scaled, changed, outputs, receiver)))
    seeds = [([], raw, wide, target)]
    if choices:
        seeds.append(min(choices, key=lambda a: a[0])[1])
    results = [explore(seed, original, encoded, weights, candidates, denominator, exponent, native) for seed in seeds]
    return dict(**meta, lattice_expansion=expand, records=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checked = controls()
    paths, code_digest = archived()
    moments, moment_digest = moment_archive()
    windows = []
    for meta, raw, weights, scale in captured_cases():
        key = meta['call'], meta['pair']
        windows.append(study(meta, raw, weights, scale, paths[key], moments[key]))
    assert len(windows) == 12
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(gzip.compress(json.dumps(dict(controls=checked, code_sha256=code_digest,
                                                          moment_sha256=moment_digest, records=windows),
                                                     allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
