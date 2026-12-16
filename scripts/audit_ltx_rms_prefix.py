"""Verify native-format errors and causal RMS-retention selections independently."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import struct
import zipfile

from sana_preparation_cut import read_array

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'data/ltx-rms-prefix-20261216/protocol.json'


def decode_code(code):
    exp, significand = divmod(code, 8)
    return ((8 + significand) << (exp - 1)) if exp else significand


def scaled_codes(values, header, bits, floating):
    factor = 1 << (bits + header - 9)
    if floating:
        codes = [decode_code(code) * factor for code in range(127)]
        target = 448
    else:
        codes = [i * (factor << 9) for i in range(8)]
        target = 7
    maximum = max(values)
    assert maximum <= codes[-1] and (maximum == 0 or 2 * maximum > codes[-1])
    assert codes[-1] == target * (1 << (bits + header))
    return codes


def search(codes, value):
    j = bisect_left(codes, value)
    if j == 0:
        return codes[0]
    twice = 2 * value
    middle = codes[j-1] + codes[j]
    return codes[j] if twice > middle or (twice == middle and j % 2 == 0) else codes[j-1]


def stats(values, record, bits):
    maximum = max(values)
    expected = sum(z*z for z in values)
    assert record['energy'] == expected
    counts = Counter(z.bit_length() for z in values)
    for i, header in enumerate(record['headers']):
        codes = scaled_codes(values, header, bits, i == 1)
        intersections = [(a + b, b - a) for a,b in zip(codes, codes[1:])]
        def radius(peak):
            return max(abs(search(codes, peak)-peak),
                       max(((span + 1) // 2 for middle, span in intersections if middle <= 2 * peak), default=0))
        actual = sum((search(codes, x)-x)**2 for x in values)
        assert record['errors'][i] == actual
        assert record['maximum'][i] == len(values) * radius(maximum)**2
        assert record['exponent_bins'][i] == sum(n * radius(min(maximum, (1 << exponent) - 1))**2
                                                  for exponent, n in counts.items())
        assert actual <= record['exponent_bins'][i] <= record['maximum'][i]


def vectors(protocol):
    bits = protocol['grid_bits']
    for path, metadata in protocol['archives'].items():
        filename = ROOT / path
        data = filename.read_bytes()
        assert len(data) == metadata['bytes'] and sha256(data).hexdigest() == metadata['sha256']
        with zipfile.ZipFile(filename) as archive:
            shape, samples = read_array(archive, 'native_regions', '<f4')
        regions, channels, time, height, width = shape
        assert channels == protocol['channels']
        area = time * height * width
        for region, t, y, x in product(range(regions),range(time),range(height),range(width)):
            site = (t * height + y) * width + x
            row = [samples[(region * channels + c) * area + site] for c in range(channels)]
            integers = []
            fits = True
            for scalar in row:
                uint = struct.unpack('<I', struct.pack('<f', scalar))[0]
                fits &= uint % 65536 == 0
                exponent, fraction = (uint >> 23) & 255, uint & ((1 << 23) - 1)
                assert exponent < 255
                if exponent == 0:
                    integers.append(fraction << (bits - 149))
                else:
                    integers.append(((1 << 23) + fraction) << (exponent - 150 + bits))
            yield metadata, region, site, (2 if fits else 4), integers


def check_policy(rec, target, charge, protocol):
    choices = rec['choices'][str(target)][charge]
    assert len(choices) == len(rec['prefix']) and all(choice in (0,1,2) for choice in choices)
    width = protocol['panel']
    bits = protocol['grid_bits']
    eps = protocol['epsilon_denominator']
    total = sum(r['energy'] for r in rec['prefix']) + rec['suffix']
    final_limit = eps * total + (protocol['channels'] << (2 * bits))
    scaled = eps * target**2
    prefix = loss = paid = 0
    if charge != 'offline':
        key = 'errors' if charge == 'measured' else charge
        for i, (row, selected) in enumerate(zip(rec['prefix'], choices, strict=True), start=1):
            prefix += row['energy']
            available = eps * prefix + ((width*i) << (2*bits))
            shortlist = [*row[key], 0]
            assert all((paid + error) * scaled > available for error in shortlist[:selected])
            paid += shortlist[selected]
            assert paid * scaled <= available
    loss = sum([*row['errors'],0][choice] for row,choice in zip(rec['prefix'],choices,strict=True))
    cost = sum(rec['widths'][choice] for choice in choices)
    assert loss*scaled <= final_limit
    if charge == 'offline':
        limits = [[*r['errors'], 0] for r in rec['prefix']]
        for candidate in product(range(3), repeat=len(limits)):
            cheaper = sum(rec['widths'][i] for i in candidate) < cost
            if cheaper:
                assert sum(row[i] for row,i in zip(limits,candidate,strict=True))*scaled > final_limit
    return cost, loss, final_limit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    digest = sha256(raw).hexdigest()
    assert (args.directory / 'protocol.txt').read_text().strip() == digest
    panel = protocol['panel']
    summary = defaultdict(Counter)
    cases = 0
    rejected = []
    exact_widths = Counter()
    with (args.directory / 'cases.jsonl').open(encoding='utf-8') as source:
        for metadata, region, site, exact_width, values in vectors(protocol):
            row = json.loads(next(source))
            assert (row['resolution'],row['call'],row['region'],row['site']) == (metadata['resolution'],metadata['call'],region,site)
            assert row['widths'] == [panel//2+1,panel+1,exact_width*panel]
            exact_widths[exact_width] += 1
            assert len(row['prefix']) == len(values)//panel-1
            for slot, frozen in enumerate(row['prefix']):
                stats(values[slot*panel:(slot+1)*panel], frozen, protocol['grid_bits'])
            assert row['suffix'] == sum(z*z for z in values[-panel:])
            cases += 1
            if not rejected:
                broken = dict(row['prefix'][0], energy=row['prefix'][0]['energy'] + 1)
                try:
                    stats(values[:panel], broken, protocol['grid_bits'])
                except AssertionError:
                    rejected.append('damaged prefix energy')
                else:
                    raise AssertionError('Modified energy was accepted')
                budget = protocol['tolerance_denominators'][0]
                invalid = dict(row, choices={str(budget): {'measured': [-1]*len(row['prefix'])}})
                try:
                    check_policy(invalid, budget, 'measured', protocol)
                except AssertionError:
                    rejected.append('invalid format id')
                else:
                    raise AssertionError('Modified format was accepted')
            for target, policy in product(protocol['tolerance_denominators'],protocol['policies']):
                cost, _, _ = check_policy(row,target,policy,protocol)
                choice = row['choices'][str(target)][policy]
                for key in ((metadata['resolution'],metadata['call'],target,policy), ('all','all',target,policy)):
                    result = summary[key]
                    result['rows'] += 1
                    result['payload_bytes'] += cost
                    result['max_payload_bytes'] = max(result['max_payload_bytes'],cost)
                    result['nonincreased_exact_bytes'] += 7 * row['widths'][-1]
                    result['int4_panels'] += choice.count(0)
                    result['fp8_panels'] += choice.count(1)
                    result['exact_panels'] += choice.count(2)
                    result['rows_at_most_896_bytes'] += int(cost <= 896)
                    result['rows_at_most_1152_bytes'] += int(cost <= 1152)
        assert next(source,None) is None
    summary_rows = [dict(resolution=k[0],call=k[1],tolerance_denominator=k[2],policy=k[3],**v)
                    for k,v in sorted(summary.items(),key=lambda item:repr(item[0]))]
    report = dict(cases=cases,exact_widths=dict(exact_widths),protocol_sha256=digest,summary=summary_rows,rejected=rejected)
    (args.directory / 'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'Verified {cases} retained numerator rows and their byte-optimal offline controls',flush=True)


if __name__ == '__main__':
    main()
