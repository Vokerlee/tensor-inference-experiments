"""Test early raw observations and construct joint moment-preserving Wan inputs."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from audit_wan_joint_temporal_cells import DIVISORS, captured_cases, output_pair, patches_of, pullback, receive, relative, verify
from contrast_operand_lowering import INPUT, transform
from joint_temporal_cells import WIDTH, encode, integer_cells, native_grid, score, spans
from joint_temporal_moments import (ObservedLane, apply_pairs, apply_triples, controls as pair_controls, direction_pairs,
                                    pair_deltas, regular_triples, triple_deltas)
from wan_moment_deadlines import controls as calendar_controls, moment, views


PRIOR = Path('reports/statistics/2026-12-18-wan-joint-temporal-cells')
FAMILIES = ((256, 'sum'), (32, 'sum'), (256, 'l1'), (256, 'ramp'), (32, 'ramp'))


def archived():
    archive = (PRIOR / 'evidence.zip').read_bytes()
    index = json.loads((PRIOR / 'index.json').read_text())
    entry, = [item for item in index['files'] if item['archive'] == 'evidence.zip']
    assert entry['bytes'] == len(archive) and entry['sha256'] == sha256(archive).hexdigest()
    with ZipFile(PRIOR / 'evidence.zip') as contents:
        prior = json.loads(gzip.decompress(contents.read('report.json.gz')))
    assert tuple(prior['denominators']) == DIVISORS
    return {(r['call'], r['pair']): r for r in prior['records']}, entry['sha256']


def menu(admission):
    assert all(value is not None for flags in admission.values() for value in flags)
    return {d: int(a) + 2 * int(b)
            for d, a, b in zip(DIVISORS, admission['direct'], admission['winograd'], strict=True)}


def restored(raw, record):
    def patch(changes):
        output = [list(row) for row in raw]
        for i, *values in changes:
            for row, x in zip(output, values, strict=True):
                row[i] = x
        return tuple(tuple(row) for row in output)

    yield raw, menu(record['original'])
    for witness in record['witnesses']:
        for i, changes in enumerate(witness['endpoints']):
            yield patch(changes), menu({key: value[i] for key, value in witness['admissions'].items()})
    for sample in record['preference_paths']:
        yield patch(sample['endpoint']), menu(sample['admission'])


def modeled_candidates(rows, encoded, weights, divisor, exponent):
    original = output_pair(weights['direct'], rows, WIDTH // 2, exponent)
    candidate = {}
    for name, pack in zip(('direct', 'winograd'), encoded, strict=True):
        unit = max(common for _, common, _ in pack)
        q = tuple(tuple(a << (unit - common) for a in row) for row, common, _ in pack)
        candidate[name] = receive(output_pair(weights[name], q, WIDTH, exponent - unit), divisor << unit)
    return original, candidate


def residuals(rows, encoded):
    return tuple(tuple((x << c) - q for x, q in zip(row, code, strict=True))
                 for row, (code, c, _) in zip(rows, encoded, strict=True))


def check_moments(old, new, encoded, grain, family):
    count = 0
    for a, b in zip(residuals(old, encoded), residuals(new, encoded), strict=True):
        for start in range(0, len(a), grain):
            aa, bb = a[start:start + grain], b[start:start + grain]
            assert sum(aa) == sum(bb)
            if family == 'l1':
                assert sum(map(abs, aa)) == sum(map(abs, bb))
            if family == 'ramp':
                assert moment(aa, 'ramp') == moment(bb, 'ramp')
            count += 1
    return count


def compare(raw, weights, scale, shift, previous):
    peak = max(1, max(abs(x) for row in raw for x in row))
    denominator = peak << scale
    exponent = -(peak.bit_length() + scale)
    original = raw, transform(INPUT, raw)
    packets = spans(len(raw[0]))
    messages = tuple(encode(rows, packets) for rows in original)
    cells = tuple(integer_cells(rows, q, packets) for rows, q in zip(original, messages, strict=True))
    grid = native_grid(shift)
    native = set(grid)
    raw_lanes = list(zip(*raw, strict=True))
    plane_lanes = zip(*original[1], strict=True)
    raw_intervals, plane_intervals = (zip(*bounds, strict=True) for bounds in cells)
    r = tuple(residuals(o, p) for o, p in zip(original, messages, strict=True))
    lanes = [ObservedLane(a, b, bounds, transformed, error) for a, b, bounds, transformed, error in
             zip(raw_lanes, plane_lanes, raw_intervals, plane_intervals, zip(*(r[0] + r[1]), strict=True), strict=True)]
    units = tuple(1 << c for block in messages for _, c, _ in block)
    reference, candidates = modeled_candidates(raw, messages, weights, denominator, exponent)
    output = receive(reference, denominator)
    assert {name: [relative(c, output, d) for d in DIVISORS] for name, c in candidates.items()} == previous['original']
    readout = [c + d - a - b for (a, b), (c, d) in zip(candidates['direct'], candidates['winograd'], strict=True)]
    if not any(readout):
        readout[0] = 1
    direction = pullback(weights['direct'], reference, denominator, readout)
    old = dict(restored(raw, previous))
    accumulated = dict(old)
    witnesses = []
    verified = 0
    for grain, family in FAMILIES:
        if family == 'ramp':
            groups, exact = regular_triples(grid, native, lanes, grain)
            find, apply = triple_deltas, apply_triples
        else:
            groups, exact = direction_pairs(grid, native, lanes, units, direction, grain, family == 'l1')
            find, apply = pair_deltas, apply_pairs
        samples = []
        width = 0
        for sense in (-1, 1):
            offsets = find(groups, direction, sense)
            for numerator in (1, 2, 4, 8):
                end = apply(lanes, groups, offsets, numerator, 8)
                if numerator == 8:
                    width += sense * sum(score(d, x) for d, x in zip(direction, end, strict=True))
                source = tuple(zip(*end, strict=True))
                verify(source, original, messages, packets, native, 'codes')
                transformed = transform(INPUT, source)
                for before, after, code in zip(original, (source, transformed), messages, strict=True):
                    verified += check_moments(before, after, code, grain, family)
                if source not in accumulated:
                    target = receive(output_pair(weights['direct'], source, WIDTH // 2, exponent), denominator)
                    labels = {name: [relative(c, target, d) for d in DIVISORS] for name, c in candidates.items()}
                    accumulated[source] = menu(labels)
                samples.append(dict(sense=sense, numerator=numerator, menus=accumulated[source],
                                    endpoint=patches_of(raw_lanes, end)))
        assert width >= 0
        witnesses.append(dict(grain=grain, family=family, groups=len(groups), exact_groups=exact,
                              directional_width=width, samples=samples))
    baseline = views(raw, list(old.items()), DIVISORS)
    augmented = views(raw, list(accumulated.items()), DIVISORS)
    return dict(verified_moments=verified, old_sources=len(old), all_sources=len(accumulated), original=menu(previous['original']),
                witnesses=witnesses, archived_view=baseline, augmented_view=augmented)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    controls = pair_controls() + calendar_controls()
    prior, digest = archived()
    rows = []
    for meta, raw, weights, scale in captured_cases():
        previous = prior[meta['call'], meta['pair']]
        assert previous['position'] == meta['position'] and previous['shift'] == meta['shift']
        rows.append(dict(**meta, **compare(raw, weights, scale, meta['shift'], previous)))
    assert len(rows) == 12
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(gzip.compress(json.dumps(dict(controls=controls, prior_sha256=digest, records=rows),
                                                       allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
