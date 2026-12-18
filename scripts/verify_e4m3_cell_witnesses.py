"""Reconstruct hosted witness endpoints and independently verify separation."""

import argparse
from bisect import bisect_left
import gzip
import json
from math import isqrt, ldexp
from pathlib import Path
import struct

from audit_paid_residual_route import prepare_weights
from learned_column_observer_inputs import PROTOCOL, captured


WIDTH = 256
Q = 1 << 40
LEVELS = [i if i < 8 else (8 + i % 8) * 2**(i // 8 - 1) for i in range(127)]


def packets(values):
    result = []
    for start in range(0, len(values), WIDTH):
        tile = values[start:start + WIDTH]
        step = 1
        while max(map(abs, tile)) > step * LEVELS[-1]:
            step *= 2
        lattice = [v * step for v in LEVELS]
        code = []
        for v in tile:
            high = bisect_left(lattice, abs(v))
            if high:
                twice = 2 * abs(v)
                midpoint = lattice[high] + lattice[high - 1]
                if twice < midpoint or (twice == midpoint and high % 2):
                    high -= 1
            code.append(high + (128 if v < 0 else 0))
        result.append((step, code))
    return result


def decoded(pack):
    return [step * LEVELS[c % 128] * (-1 if c >= 128 else 1)
            for step, codes in pack for c in codes]


def check_native(raw, exponent):
    floating = ldexp(float(raw), exponent)
    n, d = floating.as_integer_ratio()
    if exponent < 0:
        assert n << -exponent == raw * d
    else:
        assert n == (raw << exponent) * d
    word, = struct.unpack('<I', struct.pack('<f', floating))
    assert word % 65536 == 0


def round_port(value, exponent):
    sign = -1 if value < 0 else 1
    magnitude = abs(value)
    resolution = 2**max(magnitude.bit_length() - 24, -149 - exponent, 0)
    lower = magnitude - magnitude % resolution
    upper = lower + resolution
    rounded = lower if 2 * magnitude < lower + upper else upper
    if 2 * magnitude == lower + upper:
        rounded = lower if lower % (2 * resolution) == 0 else upper
    return sign * rounded


def results(weights, operand, bias, exponent, width):
    output = []
    for row, b in zip(weights, bias, strict=True):
        products = [a * x for a, x in zip(row, operand, strict=True)]
        total = 0
        for start in range(0, len(operand), width):
            total = round_port(total + sum(products[start:start + width]), exponent)
        output.append(round_port(total + b, exponent))
    return output


def normalized_interval(output, epsilon):
    norm_squared = sum(v * v for v in output) + epsilon
    magnitudes = [isqrt((v * Q)**2 // norm_squared) for v in output]
    return [(v, v + 1) if raw >= 0 else (-v - 1, -v)
            for v, raw in zip(magnitudes, output, strict=True)]


def distance_bounds(left, right):
    low, high = 0, 0
    for (a, b), (c, d) in zip(left, right, strict=True):
        low += max(a - d, c - b, 0)**2
        high += max(abs(a - d), abs(c - b))**2
    return low, high


def rms_pass(target, candidate, epsilon, divisor):
    low, high = distance_bounds(normalized_interval(target, epsilon), normalized_interval(candidate, epsilon))
    target_norm = sum(v * v for v in target)
    ceiling = Q**2 * target_norm
    factor = divisor**2 * (target_norm + epsilon)
    if high * factor <= ceiling:
        return True
    assert low * factor > ceiling
    return False


def linear_pass(target, candidate, divisor):
    distance = sum((a - b)**2 for a, b in zip(target, candidate, strict=True))
    return divisor**2 * distance <= sum(x * x for x in target)


def contrasted(output):
    return [output[i + 1] - output[i] for i in range(0, len(output), 2)]


def verify_witness(raw, q, pack, boundary, witness, weights, bias, exponent, source_exponent):
    ends, changed = [], []
    for changes in witness['endpoints']:
        assert len(set(changes)) == len(changes) and all(0 <= i < len(raw) for i in changes)
        mask = set(changes)
        endpoint = [2 * c - v if i in mask else v for i, (v, c) in enumerate(zip(raw, q, strict=True))]
        assert packets(endpoint) == pack
        for i in changes:
            assert endpoint[i] != raw[i]
            check_native(endpoint[i], source_exponent)
        for start in range(0, len(raw), WIDTH):
            old = raw[start:start + WIDTH]
            new = endpoint[start:start + WIDTH]
            codes = q[start:start + WIDTH]
            assert (min(old), max(old)) == (min(new), max(new))
            assert sorted(x - c for x, c in zip(old, codes, strict=True)) == sorted(
                x - c for x, c in zip(new, codes, strict=True))
        changed.append(mask)
        ends.append(results(weights, endpoint, bias, exponent, boundary))
    assert sorted(changed[0] ^ changed[1]) == witness['difference']
    return ends


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(gzip.decompress(args.report.read_bytes()))
    raw_weights, rows, bias, epsilon, metadata = captured(json.loads(PROTOCOL.read_bytes()), return_source_exponent=True)
    assert metadata == report['source']
    blocks, _, _, _ = prepare_weights(raw_weights)
    weights = [[v for tile in pieces for v in tile] for pieces in zip(*blocks, strict=True)]
    factor = 1 << 20
    bias = [b * factor**2 for b in bias]
    epsilon *= factor**4
    exponent = metadata['common_exponent'] - 40
    source_exponent = metadata['source_exponent'] - 20
    verified = {'endpoints': 0, 'receiver_checks': 0, 'positive_disjoint_checks': 0}
    for position, row, record in zip(metadata['selected'], rows, report['records'], strict=True):
        assert position == record['row']
        source = [x * factor for x in row]
        pack = packets(source)
        q = decoded(pack)
        y = results(weights, q, bias, exponent, WIDTH)
        native = results(weights, source, bias, exponent, WIDTH // 2)
        for mode, view in record['modes'].items():
            rms = mode == 'rms'
            candidate = y if rms else contrasted(y)

            def admissible(target, divisor):
                return rms_pass(target, candidate, epsilon, divisor) if rms else linear_pass(target, candidate, divisor)

            for threshold, passed in view['actual'].items():
                assert admissible(native if rms else contrasted(native), int(threshold)) == passed
            for witness in view['witnesses']:
                x, z = verify_witness(source, q, pack, WIDTH // 2, witness, weights, bias, exponent, source_exponent)
                verified['endpoints'] += 2
                if not rms:
                    x, z = contrasted(x), contrasted(z)
                for threshold, crosses in witness['crosses'].items():
                    divisor = int(threshold)
                    left, right = admissible(x, divisor), admissible(z, divisor)
                    assert (left != right) == crosses
                    assert (not (left and right)) == witness['alternative_fails'][threshold]
                    verified['receiver_checks'] += 2
                    if witness['disjoint'][threshold]:
                        if rms:
                            low, _ = distance_bounds(normalized_interval(x, epsilon), normalized_interval(z, epsilon))
                            assert divisor**2 * low > 4 * Q**2
                        else:
                            distance = sum((a - b)**2 for a, b in zip(x, z, strict=True))
                            bound = isqrt(sum(a * a for a in x) * Q**2) + isqrt(sum(b * b for b in z) * Q**2) + 2
                            assert distance * Q**2 * divisor**2 > bound**2
                        verified['positive_disjoint_checks'] += 1
    args.output.write_text(json.dumps(verified, indent=2) + '\n')


if __name__ == '__main__':
    main()
