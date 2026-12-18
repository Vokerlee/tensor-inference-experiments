"""Independently replay joint-Wan code messages and receiver comparisons."""

import argparse
from bisect import bisect_left
from decimal import Decimal, localcontext
import gzip
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path

from audit_wan_joint_temporal_cells import DIVISORS, EPS_DENOMINATOR, filter_routes
from contrast_operand_lowering import INPUT, flatten, transform
from learned_temporal_contrast_lowering import common_shift
from learned_wan_receiver_admission import PROTOCOL, files, wan_sources


LEVELS = tuple(k if k < 8 else (8 + k % 8) * 2**(k // 8 - 1) for k in range(127))
MARGIN = Decimal('1e-45')


def packets(rows):
    message = []
    for row in rows:
        sent = []
        for start in range(0, len(row), 256):
            data = row[start:start + 256]
            peak = max(map(abs, data))
            scale = peak.bit_length() - LEVELS[-1].bit_length() if peak else -9
            while peak << max(0, -scale) > LEVELS[-1] << max(0, scale):
                scale += 1
            level = [x << max(0, scale) for x in LEVELS]
            codes = []
            for x in data:
                z = abs(x) << max(0, -scale)
                k = bisect_left(level, z)
                if k:
                    middle = level[k - 1] + level[k]
                    if 2 * z < middle or (2 * z == middle and k % 2):
                        k -= 1
                codes.append(k + (128 if x < 0 else 0))
            sent.append((scale, tuple(codes), min(data), max(data)))
        message.append(tuple(sent))
    return tuple(message)


def decode(message):
    common = max(0, -min(item[0] for row in message for item in row))
    decoded = tuple(tuple((LEVELS[k % 128] << (scale + common)) * (-1 if k >= 128 else 1)
                          for scale, packet, _, _ in row for k in packet) for row in message)
    return decoded, common


def accumulate(weights, rows, width, exponent):
    def rounded(value):
        quantum = 1 << max(0, abs(value).bit_length() - 24, -149 - exponent)
        index, tail = divmod(value, quantum)
        bump = 2 * tail > quantum or (2 * tail == quantum and index % 2)
        return (index + bump) * quantum

    def branch(columns):
        for coeff in columns:
            result = 0
            for w, x in zip(coeff, rows, strict=True):
                if any(w):
                    for start in range(0, len(x), width):
                        stop = start + width
                        product = sum(a * b for a, b in zip(w[start:stop], x[start:stop], strict=True))
                        result = rounded(result + product)
            yield result

    return tuple(tuple(branch(w)) for w in weights)


def received(vectors, denominator):
    normalized = []
    for values in vectors:
        epsilon = Decimal(len(values) * denominator**2) / EPS_DENOMINATOR
        radius = (sum(x * x for x in values) + epsilon).sqrt()
        normalized.append(tuple(Decimal(x) / radius for x in values))
    return tuple(y - x for x, y in zip(*normalized, strict=True))


def patch(raw, changes, shift):
    modified = [list(row) for row in raw]
    seen = set()
    for i, *values in changes:
        assert 0 <= i < len(raw[0]) and i not in seen
        seen.add(i)
        for row, value in zip(modified, values, strict=True):
            m = abs(value)
            if m:
                tz = (m & -m).bit_length() - 1
                assert m.bit_length() - tz <= 8 and m.bit_length() + shift <= 261
            row[i] = value
    return tuple(map(tuple, modified))


def verify_residuals(before, after, codes, family):
    decoded, common = decode(codes)
    for a, b, q in zip(before, after, decoded, strict=True):
        x = tuple((v << common) - d for v, d in zip(a, q, strict=True))
        y = tuple((v << common) - d for v, d in zip(b, q, strict=True))
        assert tuple(map(abs, x)) == tuple(map(abs, y))
        if family == 'paired':
            for start in range(0, len(q), 256):
                assert sorted(x[start:start + 256]) == sorted(y[start:start + 256])


def accept(candidate, reference, divisor):
    cap = sum(v * v for v in reference)
    cost = sum((a - b)**2 for a, b in zip(candidate, reference, strict=True)) * divisor**2
    assert abs(cap - cost) > MARGIN
    return cost < cap


def verify_case(raw, weights, scale, record, totals):
    baseline = raw, transform(INPUT, raw)
    message = tuple(packets(x) for x in baseline)
    peak = max(map(abs, chain.from_iterable(raw)))
    denominator = peak << scale
    exponent = -(peak.bit_length() + scale)
    candidates = {}
    for route, encoded in zip(('direct', 'winograd'), message, strict=True):
        codes, unit = decode(encoded)
        candidates[route] = received(accumulate(weights[route], codes, 256, exponent - unit), denominator << unit)

    def verify_endpoint(changes, outcomes, family):
        x = patch(raw, changes, record['shift'])
        for before, after, encoded in zip(baseline, (x, transform(INPUT, x)), message, strict=True):
            assert packets(after) == encoded
            if family in ('magnitudes', 'paired'):
                verify_residuals(before, after, encoded, family)
        z = received(accumulate(weights['direct'], x, 128, exponent), denominator)
        for route, y in candidates.items():
            assert [accept(y, z, k) for k in DIVISORS] == outcomes[route]
            totals['relative_decisions'] += len(DIVISORS)
        totals['source_records'] += 1
        return z

    verify_endpoint([], record['original'], 'codes')
    for w in record['witnesses']:
        a, b = [verify_endpoint(changes, {route: values[i] for route, values in w['admissions'].items()}, w['family'])
                for i, changes in enumerate(w['endpoints'])]
        distance = sum((x - y)**2 for x, y in zip(a, b, strict=True)).sqrt()
        ceiling = sum(x * x for x in a).sqrt() + sum(y * y for y in b).sqrt()
        for k, separated in zip(DIVISORS, w['disjoint'], strict=True):
            if separated:
                assert k * distance - ceiling > MARGIN
                totals['ball_separations'] += 1
    for p in record['preference_paths']:
        verify_endpoint(p['endpoint'], p['admission'], 'codes')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(gzip.decompress(args.report.read_bytes()))
    spec = json.loads(PROTOCOL.read_bytes())
    cache = files(spec)
    frozen = gzip.decompress(cache[spec['capture'] + '/report.json.gz'])
    capture = json.loads(frozen)
    metadata = json.loads(gzip.decompress(cache[spec['weights'] + '/report.json.gz']))
    assert metadata['capture_sha256'] == sha256(frozen).hexdigest()
    records = {(r['call'], r['pair']): r for r in report['records']}
    totals = dict(source_records=0, relative_decisions=0, ball_separations=0)
    active_layer = None
    with localcontext() as context:
        context.prec = 70
        for index, (layer, call) in enumerate(spec['pairs']):
            stub = capture['calls'][call]
            blob = cache[spec['capture'] + '/' + stub['arrays']]
            for pair, location, frames in wan_sources(blob, (spec['positions'][index % len(spec['positions'])],)):
                record = records[call, pair]
                shift = common_shift(chain.from_iterable(chain.from_iterable(frames)))
                raw = tuple(flatten(tuple(x >> shift for x in tap) for tap in row) for row in frames)
                assert location == record['position'] and shift == record['shift']
                if layer != active_layer:
                    source = cache[spec['weights'] + '/' + metadata['layers'][layer]['file']]
                    weights, scale = filter_routes(source, spec['outputs'], len(raw[0]))
                    active_layer = layer
                verify_case(raw, weights, scale, record, totals)
    args.output.write_text(json.dumps(totals, indent=2) + '\n')


if __name__ == '__main__':
    main()
