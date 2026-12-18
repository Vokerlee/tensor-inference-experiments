"""Compare receiver ambiguity in jointly coded Wan temporal convolutions."""

import argparse
import gzip
from hashlib import sha256
from itertools import chain
import json
from math import isqrt, sqrt
from pathlib import Path

from contrast_operand_lowering import INPUT, flatten, round_binary, transform
from joint_temporal_cells import (WIDTH, controls, encode, integer_cells, middle_choices, mirror_choices,
                                  native_grid, nearest_joint, opposite_pairs, representable_extrema, score, spans,
                                  support)
from learned_temporal_contrast_lowering import common_shift
from learned_wan_receiver_admission import PROTOCOL, files, wan_sources, wan_weights


DIVISORS = (8, 16, 32, 64, 128)
GRID = 1 << 44
EPS_DENOMINATOR = 10**8


def filter_routes(blob, outputs, width):
    raw, _ = wan_weights(blob, outputs)
    shift = common_shift(chain.from_iterable(chain.from_iterable(raw)))
    taps = len(raw) // 3
    planes = [[flatten(raw[frame * taps + tap][channel] for tap in range(taps)) for frame in range(3)]
              for channel in range(outputs)]
    direct, winograd = ([], []), ([], [])
    peak = 0
    zero = (0,) * width
    for channel in planes:
        left, center, right = [tuple(x >> shift for x in row) for row in channel]
        a, b, c = [tuple(2 * x for x in row) for row in (left, center, right)]
        plus = tuple(x + y + z for x, y, z in zip(left, center, right, strict=True))
        minus = tuple(x - y + z for x, y, z in zip(left, center, right, strict=True))
        direct[0].append((a, b, c, zero))
        direct[1].append((zero, a, b, c))
        winograd[0].append((a, plus, minus, zero))
        winograd[1].append((zero, plus, tuple(-x for x in minus), tuple(-x for x in c)))
        peak = max(peak, max(abs(x) for vector in (left, center, right) for x in vector))
    return dict(direct=direct, winograd=winograd), peak.bit_length()


def port(weights, source, width, exponent):
    partials = []
    for column in weights:
        result = 0
        for coeff, row in zip(column, source, strict=True):
            if not any(coeff):
                continue
            terms = [a * b for a, b in zip(coeff, row, strict=True)]
            for start in range(0, len(row), width):
                result = round_binary(result + sum(terms[start:start + width]), exponent, 24, -149)
        partials.append(result)
    return partials


def output_pair(weights, rows, width, exponent):
    return tuple(port(branch, rows, width, exponent) for branch in weights)


def receive(vectors, denominator):
    normal = []
    for branch in vectors:
        div = EPS_DENOMINATOR * sum(y * y for y in branch) + len(branch) * denominator**2
        bounds = []
        for y in branch:
            low = isqrt(EPS_DENOMINATOR * (y * GRID)**2 // div)
            bounds.append((low, low + 1) if y >= 0 else (-low - 1, -low))
        normal.append(bounds)
    return tuple((c - b, d - a) for (a, b), (c, d) in zip(*normal, strict=True))


def norm_squared(bounds):
    return (sum(max(0, a, -b)**2 for a, b in bounds),
            sum(max(abs(a), abs(b))**2 for a, b in bounds))


def distance_squared(left, right):
    return norm_squared([(a - d, b - c) for (a, b), (c, d) in zip(left, right, strict=True)])


def relative(right, reference, divisor):
    low, high = distance_squared(right, reference)
    energy_low, energy_high = norm_squared(reference)
    if divisor**2 * high <= energy_low:
        return True
    if divisor**2 * low > energy_high:
        return False
    return None


def disjoint(left, right, divisor):
    radius = isqrt(norm_squared(left)[1]) + isqrt(norm_squared(right)[1]) + 2
    return divisor**2 * distance_squared(left, right)[0] > radius**2


def pullback(weights, outputs, denominator, readout):
    """Integer approximation of the RMS-normalized contrast derivative."""
    gradient = []
    for sign, branch in zip((-1, 1), outputs, strict=True):
        mass = sum(y * y for y in branch) + len(branch) * denominator**2 / EPS_DENOMINATOR
        root = sqrt(mass)
        inner = sum(a * b for a, b in zip(readout, branch, strict=True)) / mass
        gradient.append([sign * (value - inner * v) / root for value, v in zip(readout, branch, strict=True)])
    rescale = (1 << 36) / max(abs(v) for row in gradient for v in row)
    integer = [[round(rescale * v) for v in branch] for branch in gradient]
    lanes = len(weights[0][0][0])
    values = [[0] * lanes for _ in range(4)]
    for branch, multipliers in zip(weights, integer, strict=True):
        for columns, v in zip(branch, multipliers, strict=True):
            for dest, coeff in zip(values, columns, strict=True):
                for j, a in enumerate(coeff):
                    dest[j] += a * v
    return list(zip(*values, strict=True))


def verify(source, original, encoded, packets, native, mode):
    for row in source:
        assert all(x in native for x in row)
    current = (source, transform(INPUT, source))
    for old, new, codes in zip(original, current, encoded, strict=True):
        assert encode(new, packets) == codes
        for a, b, (q, common, _) in zip(old, new, codes, strict=True):
            for start, stop in packets:
                assert (min(a[start:stop]), max(a[start:stop])) == (min(b[start:stop]), max(b[start:stop]))
                assert all(symbol or (x < 0) == (y < 0) for x, y, symbol in
                           zip(a[start:stop], b[start:stop], q[start:stop], strict=True))
                if mode != 'codes':
                    u = [x * (1 << common) - z for x, z in zip(a[start:stop], q[start:stop], strict=True)]
                    v = [x * (1 << common) - z for x, z in zip(b[start:stop], q[start:stop], strict=True)]
                    assert list(map(abs, u)) == list(map(abs, v))
                    if mode == 'paired':
                        assert sorted(u) == sorted(v)


def select(direction, lanes, middle, mirrors, pairs):
    joint = [support(options, d) for options, d in zip(middle, direction, strict=True)]
    reflected = [max(options, key=lambda lane: score(d, lane)) for options, d in zip(mirrors, direction, strict=True)]
    paired = list(lanes)
    for i, j, a, b in pairs:
        current = score(direction[i], lanes[i]) + score(direction[j], lanes[j])
        moved = score(direction[i], a) + score(direction[j], b)
        if moved > current:
            paired[i], paired[j] = a, b
    return dict(codes=joint, magnitudes=reflected, paired=paired)


def patches_of(lanes, end):
    return [[i, *after] for i, (before, after) in enumerate(zip(lanes, end, strict=True)) if before != after]


def preference_path(candidate, raw_case, capture, reference, denominator, exp, fallback_direction):
    original, encoded, packets, native, grid, lanes, middles = capture
    readout = [c + d - a - b for (a, b), (c, d) in zip(candidate['direct'], candidate['winograd'], strict=True)]
    direction = pullback(raw_case, reference, denominator, readout) if any(readout) else fallback_direction
    results = []
    for sign in (-1, 1):
        extremum = [support(options, tuple(sign * x for x in d)) for options, d in zip(middles, direction, strict=True)]
        for numerator in (1, 2, 4, 8, 16, 32):
            end = (extremum if numerator == 32 else
                   [nearest_joint(grid, options, start, target, numerator, 32)
                    for options, start, target in zip(middles, lanes, extremum, strict=True)])
            rows = tuple(zip(*end, strict=True))
            verify(rows, original, encoded, packets, native, 'codes')
            point = receive(output_pair(raw_case, rows, WIDTH // 2, exp), denominator)
            admission = {r: [relative(y, point, d) for d in DIVISORS] for r, y in candidate.items()}
            # The original source is already in the archive. Keep exact patches for
            # every added sampling point to allow independent receiver replays.
            results.append(dict(sign=sign, numerator=numerator, admission=admission, endpoint=patches_of(lanes, end)))
    return results


def study_case(raw, weights, weight_scale, source_shift):
    source_max = max(1, max(abs(x) for x in chain.from_iterable(raw)))
    exp = -(weight_scale + source_max.bit_length())
    denominator = source_max << weight_scale
    reference = output_pair(weights['direct'], raw, WIDTH // 2, exp)
    original = raw, transform(INPUT, raw)
    packets = spans(len(raw[0]))
    encoded = tuple(encode(rows, packets) for rows in original)
    cells = tuple(integer_cells(rows, codes, packets) for rows, codes in zip(original, encoded, strict=True))
    grid = native_grid(source_shift)
    native = set(grid)
    lanes = list(zip(*raw, strict=True))
    planes = list(zip(*original[1], strict=True))
    raw_cells, plane_cells = (list(zip(*part, strict=True)) for part in cells)
    raw_codes, plane_codes = (list(zip(*(code for code, _, _ in part), strict=True)) for part in encoded)
    raw_units, plane_units = (tuple(1 << common for _, common, _ in part) for part in encoded)
    middles, mirrors, exact = [], [], 0
    for x, t, a, b, q, p in zip(lanes, planes, raw_cells, plane_cells, raw_codes, plane_codes, strict=True):
        possibilities, complete = middle_choices(grid, a, b, x)
        middles.append(possibilities)
        exact += complete
        mirrors.append(mirror_choices(grid, x, t, a, b, q, p, raw_units, plane_units))
    pairs = opposite_pairs(lanes, mirrors, packets)

    candidate = {}
    for route, pack in zip(('direct', 'winograd'), encoded, strict=True):
        exponent = max(common for _, common, _ in pack)
        q = tuple(tuple(a << (exponent - common) for a in row) for row, common, _ in pack)
        candidate[route] = receive(output_pair(weights[route], q, WIDTH, exp - exponent), denominator << exponent)
    origin = receive(reference, denominator)
    base = {r: [relative(y, origin, d) for d in DIVISORS] for r, y in candidate.items()}

    failures = []
    candidates = zip(*weights['direct'], strict=True)
    free = [tuple(x for x in (representable_extrema(grid, rng) for rng in lane)) for lane in raw_cells]
    axis = max(enumerate(candidates), key=lambda item: sum((a - b)**2 for a, b in
               zip(chain.from_iterable(item[1][0]), chain.from_iterable(item[1][1]), strict=True)))[0]
    readout = [int(i == axis) for i in range(len(reference[0]))]
    gradient = pullback(weights['direct'], reference, denominator, readout)
    left, right = (branch[axis] for branch in weights['direct'])
    linear = list(zip(*(tuple(b - a for a, b in zip(x, y, strict=True)) for x, y in zip(left, right, strict=True)),
                      strict=True))
    for name, direction in (('linear', linear), ('normalized', gradient)):
        results, margins = [], []
        for sense in (1, -1):
            signed = [tuple(sense * a for a in row) for row in direction]
            chosen = select(signed, lanes, middles, mirrors, pairs)
            raw_peak = sum(max(s * a, s * b) for row, bound in zip(signed, free, strict=True)
                           for s, (a, b) in zip(row, bound, strict=True))
            maxima = {key: sum(score(d, x) for d, x in zip(signed, values, strict=True))
                      for key, values in chosen.items()}
            origin_score = sum(score(d, x) for d, x in zip(signed, lanes, strict=True))
            assert raw_peak >= maxima['codes'] >= origin_score
            margins.append(dict(raw=raw_peak - origin_score,
                                **{key: value - origin_score for key, value in maxima.items()}))
            results.append(chosen)
        for mode, a0 in results[0].items():
            spaces, patches = [], []
            for end in (a0, results[1][mode]):
                rows = tuple(zip(*end, strict=True))
                verify(rows, original, encoded, packets, native, mode)
                spaces.append(receive(output_pair(weights['direct'], rows, WIDTH // 2, exp), denominator))
                patches.append(patches_of(lanes, end))
            admission = {r: [[relative(y, z, d) for d in DIVISORS] for z in spaces] for r, y in candidate.items()}
            menus = [[sorted(r for r in admission if admission[r][part][i] is True) for i in range(len(DIVISORS))]
                     for part in (0, 1)]
            failures.append(dict(direction=name, family=mode, margins=margins, endpoints=patches, admissions=admission,
                                 menus=menus, disjoint=[disjoint(*spaces, d) for d in DIVISORS]))
    paths = preference_path(candidate, weights['direct'], (original, encoded, packets, native, grid, lanes, middles),
                            reference, denominator, exp, gradient)
    return dict(exact_lanes=exact, lanes=len(lanes), mirror_lanes=sum(len(v) > 1 for v in mirrors),
                paired_toggles=len(pairs), receiver_axis=axis, original=base, witnesses=failures, preference_paths=paths)


def captured_cases():
    """Restore the same source windows and prepared weight banks as the replay."""
    spec = json.loads(PROTOCOL.read_bytes())
    cache = files(spec)
    frozen = gzip.decompress(cache[spec['capture'] + '/report.json.gz'])
    capture = json.loads(frozen)
    coefficients = json.loads(gzip.decompress(cache[spec['weights'] + '/report.json.gz']))
    assert coefficients['capture_sha256'] == sha256(frozen).hexdigest()
    active_layer = None
    for index, (layer, call) in enumerate(spec['pairs']):
        sample = capture['calls'][call]
        learned = coefficients['layers'][layer]
        archive = cache[spec['capture'] + '/' + sample['arrays']]
        assert sample['layer'] == learned['layer'] and sha256(archive).hexdigest() == sample['arrays_sha256']
        for pair, location, frames in wan_sources(archive, (spec['positions'][index % len(spec['positions'])],)):
            shift = common_shift(chain.from_iterable(chain.from_iterable(frames)))
            raw = tuple(flatten(tuple(x >> shift for x in tap) for tap in row) for row in frames)
            if layer != active_layer:
                blob = cache[spec['weights'] + '/' + learned['file']]
                assert sha256(blob).hexdigest() == learned['sha256']
                weights, weight_scale = filter_routes(blob, spec['outputs'], len(raw[0]))
                active_layer = layer
            yield dict(call=call, pair=pair, position=location, shift=shift), raw, weights, weight_scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checked = controls()
    records = [dict(**meta, **study_case(raw, weights, scale, meta['shift']))
               for meta, raw, weights, scale in captured_cases()]
    assert len(records) == 12
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(gzip.compress(json.dumps(dict(controls=checked, denominators=DIVISORS, records=records),
                                                       allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
