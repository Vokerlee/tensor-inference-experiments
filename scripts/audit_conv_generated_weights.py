"""Independently verify finite integer weight generation and receiving errors."""

import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile

from sana_preparation_cut import read_array

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'data/conv-generated-weights-20261216/protocol.json'
G2 = ((2, 0, 0), (1, 1, 1), (1, -1, 1), (0, 0, 2))
B = ((1, 0, -1, 0), (0, 1, 1, 0), (0, -1, 1, 0), (0, 1, 0, -1))
A = ((1, 1, 1, 0), (0, 1, -1, -1))


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def verify_weight(kernel, record):
    cap = record['cap']
    width = Fraction(record['step'])
    positions = [group for row in kernel for group in (*row, *(dot(g, row) / 2 for g in G2))]
    assert width > 0 and width.numerator.bit_count() == width.denominator.bit_count() == 1
    extent = max(map(abs, positions))
    assert cap * width / 2 < extent <= cap * width if extent else width == 1
    expected_breaks = 0
    can_half = True
    for k, nearest, repaired, full in zip(kernel, record['direct'], record['parity_taps'],
                                          record['parity_planes'], strict=True):
        units = [z / width for z in k]
        independent = [round(dot(g, units) / 2) for g in G2]
        assert nearest == list(map(round, units))
        expected_breaks += independent[1] - independent[2] != nearest[1]
        assert all(abs(z) <= cap for z in (*nearest, *repaired, *full))
        assert sum(repaired) % 2 == 0
        assert all(2 * x == dot(g, repaired) for x, g in zip(full, G2, strict=True))
        def dist(taps):
            return sum((a - b)**2 for a, b in zip(units, taps, strict=True))
        chosen = dist(repaired)
        for changed in product(*[range(max(-cap, n-1), min(cap, n+1)+1) for n in nearest]):
            if sum(changed) % 2 == 0:
                assert dist(changed) >= chosen
        assert sum(abs(a - b) for a, b in zip(nearest, repaired, strict=True)) <= 1
        expected_half = [dot(g, nearest) for g in G2]
        can_half &= all(abs(z) <= cap for z in expected_half)
    assert record['center_breaks'] == expected_breaks and can_half == (record['half_planes'] is not None)
    if can_half:
        assert record['half_planes'] == [[dot(g, k) for g in G2] for k in record['direct']]
    return width


def source_quant(rows, cap, transformed):
    values = [[dot(b, row) for b in B] for row in rows] if transformed else rows
    maximum = max(abs(z) for row in values for z in row)
    if not maximum:
        return [[0] * 4 for _ in range(4)]
    ratio = maximum / cap
    power = ratio.numerator.bit_length() - ratio.denominator.bit_length()
    scale = Fraction(2)**power
    if scale < ratio:
        scale *= 2
    return [[scale * round(z / scale) for z in row] for row in values]


def receive(rows, weights, transform):
    if transform:
        return [sum(A[x][p] * rows[y+i][p] * weights[i][p] for i, p in product(range(3), range(4)))
                for y, x in product(range(2), repeat=2)]
    return [sum(rows[y+i][x+j] * w for i, row in enumerate(weights) for j, w in enumerate(row))
            for y, x in product(range(2), repeat=2)]


def audit_sample(rows, kernel, scale, original_step, rec, cap, saved):
    first = source_quant(rows, cap, False)
    follow = source_quant(rows, cap, True)
    common = [[dot(b, row) for b in B] for row in first]
    ref = receive(rows, kernel, False)
    metrics = []
    for policy in range(3):
        if policy == 0:
            source_codes, transformed, transformed_scale = rec['direct'], None, scale
        elif policy == 2 and rec['half_planes'] is not None:
            source_codes, transformed, transformed_scale = rec['direct'], rec['half_planes'], scale / 2
        else:
            source_codes, transformed, transformed_scale = rec['parity_taps'], rec['parity_planes'], scale
        base = receive(first, [[scale * z for z in row] for row in source_codes], False)
        if transformed is not None:
            weights = [[transformed_scale * z for z in row] for row in transformed]
            assert base == receive(common, weights, True)
            outputs = [base, receive(follow, weights, True)]
        else:
            outputs = [base, None]
        losses = []
        for result in outputs:
            if result is None:
                losses.append(None)
                continue
            weighted = [(a * original_step, b * original_step) for a, b in zip(ref, result, strict=True)]
            losses.append([sum((a - b)**2 for a, b in weighted),
                           sum((max(0, a) - max(0, b))**2 for a, b in weighted)])
        assert [None if x is None else list(map(str, x)) for x in losses] == saved[policy]
        metrics.append(losses)
    return metrics, [sum((v * original_step)**2 for v in ref),
                     sum((max(0, v) * original_step)**2 for v in ref)]


def source(item):
    path = ROOT / item['path']
    data = path.read_bytes()
    assert len(data) == item['bytes'] and sha256(data).hexdigest() == item['sha256']
    return zipfile.ZipFile(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    assert (args.directory / 'protocol.txt').read_text().strip() == sha256(raw).hexdigest()
    summary = defaultdict(lambda: defaultdict(int))
    filters = samples = 0
    controls = []
    kernel_row = ((1, 0, 0, 0), (0, 1, -1, 0), (0, 0, 0, 1))
    with (args.directory / 'cases.jsonl').open(encoding='utf-8') as stream:
        for item in protocol['archives']:
            with source(item['weights']) as weights, source(item['capture']) as capture:
                _, indexes = read_array(weights, 'channel_indices', '<i8')
                _, codes = read_array(weights, 'spatial8_codes', '<i2')
                _, steps = read_array(weights, 'spatial8_steps', '<f4')
                (_, channels, height, width), patches = read_array(capture, 'patches', '<f4')
            for slot in range(0, len(indexes), protocol['filter_stride']):
                matrix = [codes[16 * slot + 4 * i:16 * slot + 4 * (i + 1)] for i in range(4)]
                kernel = [[Fraction(sum(p[i] * matrix[i][j] * q[j] for i, j in product(range(4), repeat=2)), 4)
                           for q in kernel_row] for p in kernel_row]
                assert all(z.denominator == 1 for row in kernel for z in row)
                for cap in protocol['weight_caps']:
                    rec = json.loads(next(stream))
                    assert (rec['operator'], rec['slot'], rec['cap']) == (item['operator'], slot, cap)
                    scale = verify_weight(kernel, rec)
                    filters += 1
                    result = summary[(item['operator'], cap)]
                    result['filters'] += 1
                    result['center_breaks'] += rec['center_breaks']
                    result['parity_changed_filters'] += int(rec['direct'] != rec['parity_taps'])
                    result['half_fits'] += int(rec['half_planes'] is not None)
                    for patch, saved in zip(protocol['patches'], rec['samples'], strict=True):
                        assert 0 <= indexes[slot] < channels
                        start = (patch * channels + indexes[slot]) * height * width
                        rows = [[Fraction(patches[start + i*width + j]) for j in range(4)] for i in range(4)]
                        original_step = 4 * Fraction(steps[slot])
                        losses, ref = audit_sample(rows, kernel, scale, original_step, rec,
                                                   protocol['activation_cap'], saved)
                        samples += 1
                        for i, key in enumerate(('raw', 'relu')):
                            result['reference_' + key] += ref[i]
                            for name, loss in zip(protocol['policies'], losses, strict=True):
                                result[name + '_common_' + key] += loss[0][i]
                                if loss[1] is not None:
                                    result[name + '_native_' + key] += loss[1][i]
                    if not controls:
                        for broken in (dict(rec, center_breaks=rec['center_breaks'] + 1), dict(rec, step='3')):
                            try:
                                verify_weight(kernel, broken)
                            except AssertionError:
                                controls.append('mismatch count' if broken['step'] == rec['step'] else 'weight scale')
                            else:
                                raise AssertionError('A damaged rounding record passed')
        assert next(stream, None) is None
    assert len(controls) == 2
    report = dict(filters=filters, samples=samples, rejected=controls,
                  summary=[dict(operator=key[0], cap=key[1], **{name:str(value) for name, value in item.items()})
                           for key, item in sorted(summary.items())])
    (args.directory / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Verified {filters} weight paths and {samples} captured source comparisons', flush=True)


if __name__ == '__main__':
    main()
