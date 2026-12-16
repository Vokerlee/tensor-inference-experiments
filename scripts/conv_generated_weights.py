"""Compare lattice-compatible generated weights on archived SANA fragments."""

import argparse
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile

from sana_preparation_cut import read_array

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'data/conv-generated-weights-20261216/protocol.json'


def load_archive(item):
    path = ROOT / item['path']
    raw = path.read_bytes()
    assert len(raw) == item['bytes'] and sha256(raw).hexdigest() == item['sha256']
    return zipfile.ZipFile(path)


def step(values, cap):
    magnitude = max(map(abs, values))
    if not magnitude:
        return Q(1)
    width = Q(1)
    while magnitude > cap * width:
        width *= 2
    while magnitude <= cap * width / 2:
        width /= 2
    return width


def weight_transform(row):
    a, b, c = row
    return (a, (a + b + c) / 2, (a - b + c) / 2, c)


def encode(kernel, cap):
    transformed = [weight_transform(row) for row in kernel]
    scale = step([z for row in (*kernel, *transformed) for z in row], cap)
    normalized = [tuple(z / scale for z in row) for row in kernel]
    nearest = [tuple(round(z) for z in row) for row in normalized]
    repaired = []
    for row, codes in zip(normalized, nearest, strict=True):
        if sum(codes) % 2 == 0:
            repaired.append(codes)
            continue
        alternatives = []
        for tap, direction in product(range(3), (-1, 1)):
            altered = list(codes)
            altered[tap] += direction
            if max(map(abs, altered)) <= cap:
                distance = sum((a - b)**2 for a, b in zip(row, altered, strict=True))
                alternatives.append((distance, tap, direction, tuple(altered)))
        repaired.append(min(alternatives)[-1])
    half = [[int(2 * z) for z in weight_transform(tuple(map(Q, row)))] for row in nearest]
    fits = all(abs(z) <= cap for row in half for z in row)
    parity = [[int(z) for z in weight_transform(tuple(map(Q, row)))] for row in repaired]
    assert all(abs(z) <= cap for row in nearest + repaired + parity for z in row)
    assert all(weight_transform(tuple(map(Q, row))) == tuple(w)
               for row, w in zip(repaired, parity, strict=True))
    independent = [[round(z / scale) for z in row] for row in transformed]
    center_breaks = sum(row[1] - row[2] != base[1] for row, base in zip(independent, nearest, strict=True))
    return scale, nearest, repaired, parity, half if fits else None, center_breaks


def activation_transform(row):
    a, b, c, d = row
    return a - c, b + c, c - b, b - d


def direct(source, kernel):
    return [sum(source[y + i][x + j] * kernel[i][j] for i, j in product(range(3), repeat=2))
            for y, x in product(range(2), repeat=2)]


def reconstructed(transformed, weights):
    result = []
    for y in range(2):
        plane = [sum(transformed[y + i][j] * weights[i][j] for i in range(3)) for j in range(4)]
        result.extend((plane[0] + plane[1] + plane[2], plane[1] - plane[2] - plane[3]))
    return result


def values(archive, patch, channel):
    shape, patches = archive
    _, channels, height, width = shape
    assert channel < channels
    start = (patch * channels + channel) * height * width
    return [tuple(Q(value) for value in patches[start + row * width:start + row * width + 4])
            for row in range(4)]


def encode_source(source, cap, transpose=False):
    mapped = [activation_transform(row) for row in source] if transpose else source
    scale = step([z for row in mapped for z in row], cap)
    return [tuple(scale * round(z / scale) for z in row) for row in mapped]


def errors(reference, output):
    zero = Q(0)
    sum_sq = lambda pairs: sum((a - b)**2 for a, b in pairs)
    raw = sum_sq(zip(reference, output, strict=True))
    relu = sum_sq((max(a, zero), max(b, zero)) for a, b in zip(reference, output, strict=True))
    return [str(raw), str(relu)]


def observe(source, kernel, cap, weight, spatial_step):
    scale, nearest, repaired, parity, half, _ = weight
    qsource = encode_source(source, cap)
    transformed_common = [activation_transform(row) for row in qsource]
    transformed_int4 = encode_source(source, cap, transpose=True)
    true = direct(source, kernel)
    policies = [(nearest, None, scale), (repaired, parity, scale),
                (nearest, half, scale / 2) if half is not None else (repaired, parity, scale)]
    result = []
    for raw_weights, planes, plane_step in policies:
        spatial = direct(qsource, [[scale * z for z in row] for row in raw_weights])
        native = None
        if planes is not None:
            decoded = [[plane_step * z for z in row] for row in planes]
            assert spatial == reconstructed(transformed_common, decoded)
            native = reconstructed(transformed_int4, decoded)
        reference = [spatial_step * value for value in true]
        result.append([errors(reference, [spatial_step * value for value in spatial]),
                       errors(reference, [spatial_step * value for value in native]) if native is not None else None])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / 'cases.jsonl').open('w', encoding='utf-8') as output:
        for item in protocol['archives']:
            with load_archive(item['weights']) as weights, load_archive(item['capture']) as capture:
                _, indexes = read_array(weights, 'channel_indices', '<i8')
                _, coefficients = read_array(weights, 'spatial8_codes', '<i2')
                _, scales = read_array(weights, 'spatial8_steps', '<f4')
                patch_array = read_array(capture, 'patches', '<f4')
            for slot in range(0, len(indexes), protocol['filter_stride']):
                planes = [coefficients[16 * slot + 4 * i:16 * slot + 4 * i + 4] for i in range(4)]
                rows = (planes[0], tuple(a - b for a, b in zip(planes[1], planes[2], strict=True)), planes[3])
                kernel = [(Q(row[0], 4), Q(row[1] - row[2], 4), Q(row[3], 4)) for row in rows]
                assert all(z.denominator == 1 for row in kernel for z in row)
                base_step = 4 * Q(scales[slot])
                assert base_step > 0
                sources = [values(patch_array, patch, indexes[slot]) for patch in protocol['patches']]
                for cap in protocol['weight_caps']:
                    weight = encode(kernel, cap)
                    scale, nearest, repaired, parity, half, breaks = weight
                    row = dict(operator=item['operator'], slot=slot, cap=cap, step=str(scale), direct=nearest,
                               parity_taps=repaired, parity_planes=parity, half_planes=half, center_breaks=breaks,
                               samples=[observe(x, kernel, protocol['activation_cap'], weight, base_step) for x in sources])
                    print(json.dumps(row, separators=(',', ':')), file=output)
    (args.output / 'protocol.txt').write_text(sha256(raw).hexdigest() + '\n')


if __name__ == '__main__':
    main()
