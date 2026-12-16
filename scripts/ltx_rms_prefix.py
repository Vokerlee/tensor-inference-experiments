"""Encode delayed RMS numerators under causal original-energy budgets."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from hashlib import sha256
from itertools import accumulate, product
import json
from pathlib import Path
import struct
import zipfile

from sana_preparation_cut import read_array

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'data/ltx-rms-prefix-20261216/protocol.json'
LEVELS = (
    tuple(512 * i for i in range(8)),
    tuple(range(8)) + tuple((8 + fraction) << (exponent - 1)
                            for exponent in range(1, 16) for fraction in range(7 if exponent == 15 else 8)),
)


def loaded(item, path, grid_bits):
    raw = (ROOT / path).read_bytes()
    assert len(raw) == item['bytes'] and sha256(raw).hexdigest() == item['sha256']
    with zipfile.ZipFile(ROOT / path) as archive:
        shape, flat = read_array(archive, 'native_regions', '<f4')
    regions, channels, time, height, width = shape
    sites = time * height * width
    for region, site in product(range(regions), range(sites)):
        row = flat[region * channels * sites + site:(region + 1) * channels * sites:sites]
        exact = 2 if all(struct.unpack('<I', struct.pack('<f', value))[0] & 65535 == 0 for value in row) else 4
        values = []
        for value in row:
            n, d = abs(value).as_integer_ratio()
            assert (1 << grid_bits) % d == 0
            values.append(n * ((1 << grid_bits) // d))
        yield region, site, exact, values


def nearest(levels, value):
    high = bisect_left(levels, value)
    low = max(0, high - 1)
    return levels[min((high, low), key=lambda code: (abs(levels[code] - value), code % 2))]


def stats(values, grid_bits):
    peak = max(values)
    histogram = Counter(value.bit_length() for value in values)
    record = {'energy': sum(z*z for z in values), 'errors': [], 'maximum': [], 'exponent_bins': [], 'headers': []}
    for menu in LEVELS:
        target = menu[-1] >> 9
        scale_bits = ((peak + target - 1) // target - 1).bit_length() if peak else grid_bits
        assert scale_bits >= 9 and -128 <= scale_bits - grid_bits <= 127
        unit = 1 << (scale_bits - 9)
        codes = [unit * rung for rung in menu]
        mids = [a + b for a, b in zip(codes, codes[1:])]
        gaps = [b - a for a, b in zip(codes, codes[1:])]
        largest = [0, *accumulate(gaps, max)]
        def upper(bound):
            half_gap = (largest[bisect_right(mids, 2 * bound)] + 1) // 2
            return max(abs(nearest(codes, bound) - bound), half_gap)**2
        record['errors'].append(sum((nearest(codes, z) - z)**2 for z in values))
        record['maximum'].append(len(values) * upper(peak))
        record['exponent_bins'].append(sum(count * upper(min(peak, (1 << power) - 1))
                                           for power, count in histogram.items()))
        record['headers'].append(scale_bits - grid_bits)
    return record


def decision(records, suffix, widths, panel, target, epsilon_den, grid_bits, policy):
    scaled_epsilon = 1 << (2 * grid_bits)
    if policy == 'offline':
        limit = (epsilon_den * (suffix + sum(r['energy'] for r in records))
                 + (len(records) + 1) * panel * scaled_epsilon)
        frontier = {0: (0, ())}
        for record in records:
            next_frontier = {}
            for previous_cost, (previous_error, previous_choices) in frontier.items():
                for index, (width, error) in enumerate(zip(widths, [*record['errors'], 0], strict=True)):
                    cost = previous_cost + width
                    candidate = (previous_error + error, (*previous_choices, index))
                    if cost not in next_frontier or candidate < next_frontier[cost]:
                        next_frontier[cost] = candidate
            frontier = next_frontier
        return list(frontier[min(cost for cost, (loss, _) in frontier.items()
                                 if loss * epsilon_den * target**2 <= limit)][1])
    charge = 'errors' if policy == 'measured' else policy
    credit = 0
    choices = []
    for record in records:
        credit += epsilon_den * record['energy'] + panel * scaled_epsilon
        local = [loss * epsilon_den * target**2 for loss in [*record[charge], 0]]
        selection = next(i for i, liability in enumerate(local) if liability <= credit)
        credit -= local[selection]
        choices.append(selection)
    return choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    bits, panel = protocol['grid_bits'], protocol['panel']
    args.output.mkdir(parents=True, exist_ok=False)
    count = 0
    with (args.output / 'cases.jsonl').open('w', encoding='utf-8') as output:
        for path, item in protocol['archives'].items():
            for region, site, exact, values in loaded(item, path, bits):
                assert len(values) == protocol['channels']
                records = [stats(values[i:i+panel], bits) for i in range(0, len(values) - panel, panel)]
                suffix = sum(z*z for z in values[-panel:])
                widths = (panel // 2 + 1, panel + 1, panel * exact)
                decisions = {str(t): {policy: decision(records, suffix, widths, panel, t,
                                                       protocol['epsilon_denominator'], bits, policy)
                                      for policy in protocol['policies']} for t in protocol['tolerance_denominators']}
                result = dict(resolution=item['resolution'], call=item['call'], region=region, site=site,
                              widths=widths, prefix=records, suffix=suffix, choices=decisions)
                print(json.dumps(result, separators=(',', ':')), file=output)
                count += 1
    (args.output / 'protocol.txt').write_text(sha256(raw).hexdigest() + '\n')
    print(f'Evaluated {count} retained numerator rows', flush=True)


if __name__ == '__main__':
    main()
