"""Price a delayed encoding decision at a common post-SiLU tolerance."""
import argparse
from collections import defaultdict
from hashlib import sha256
import io
import json
from math import fsum, sqrt
from pathlib import Path
from zipfile import ZipFile

from ltx_silu_retention import (
    LEVELS, PROTOCOL, SLOPE_DENOMINATOR, activation, carrier, load_vectors, slope_bound,
)


def observations(row, fixture, protocol):
    grid = 1 << protocol['grid_bits']
    epsilon = protocol['epsilon_denominator']
    width, count = protocol['panel'], protocol['channels']
    energy = [count * grid**2]
    parts = [row[i:i + width] for i in range(0, count, width)]
    for block in parts:
        energy.append(energy[-1] + epsilon * sum(x*x for x in block))
    scale = sqrt(count * epsilon / energy[-1])
    options = []
    for i, block in enumerate(parts[:-1]):
        affine = [fixture[(i * width + j) % len(fixture)] for j in range(width)]
        modes = []
        for levels in LEVELS:
            decoded = carrier(block, levels, grid)[2]
            terms = [((q - x)**2 * gain**2, max(x*gain, q*gain), shift)
                     for x, q, (gain, shift) in zip(block, decoded, affine, strict=True)]
            error = fsum((activation(x, g, s, scale) - activation(q, g, s, scale))**2
                         for x, q, (g, s) in zip(block, decoded, affine, strict=True))
            modes.append((terms, error))
        options.append(modes)
    return energy, options


def policy(energy, options, protocol, delay, target):
    width, count = protocol['panel'], protocol['channels']
    exact = 2 * width
    sizes = [width//2+1, width+1, exact]
    factor = 4 * count * protocol['epsilon_denominator']
    penalty = protocol['epsilon_denominator'] * target**2
    total, liability, in_place, copied = 0, 0, 0, 0
    observed_errors, formats = [], []
    next_group = 0
    for delivered in range(1, count//width+1):
        pending = delivered - next_group
        in_place = max(in_place, total + pending * exact)
        copied = max(copied, total + pending * exact)
        credit = energy[delivered] * SLOPE_DENOMINATOR**2
        while next_group < len(options) and (delivered >= next_group + 1 + delay or delivered == count//width):
            best, charge, error = 2, 0, 0.0
            for index, (terms, actual) in enumerate(options[next_group]):
                estimate = sum(delta * slope_bound('prefix', top, shift, energy[delivered], factor)**2
                               for delta, top, shift in terms)
                if (liability + estimate) * penalty <= credit:
                    best, charge, error = index, estimate, actual
                    break
            pending = delivered - next_group
            scratch = sizes[best] if best < 2 else 0
            copied = max(copied, total + pending * exact + scratch)
            total += sizes[best]
            liability += charge
            observed_errors.append(error)
            formats.append(best)
            next_group += 1
    assert len(formats) == len(options)
    rms = sqrt(fsum(observed_errors) / count)
    assert rms <= 1 / target + 1e-12
    assert copied >= in_place >= total + exact
    return dict(payload=total, peak=in_place, copy_peak=copied, rms=rms, formats=formats)


def original_choices(protocol):
    path = Path(__file__).resolve().parents[1] / '2026-12-16-ltx-silu-retention/evidence.zip'
    payload = path.read_bytes()
    assert sha256(payload).hexdigest() == 'cbfce928df81b0a1b028bb385167ee57f865486f6e17369c5b7bae9b9d7418ca'
    with ZipFile(io.BytesIO(payload)) as archive:
        assert archive.read('protocol.txt').decode().strip() == sha256(PROTOCOL.read_bytes()).hexdigest()
        records = [json.loads(line) for line in archive.read('cases.jsonl').splitlines()]
    result = {(tuple(row['labels']), row['fixture']): row['policies']['32']['prefix']
              for row in records}
    assert len(result) == len(records) and 'prefix' in protocol['policies']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_bytes())
    totals = defaultdict(lambda: defaultdict(int))
    data = []
    original = original_choices(protocol)
    for labels, row in load_vectors(protocol):
        for name, fixture in protocol['fixtures'].items():
            energy, options = observations(row, fixture, protocol)
            choices = {d: policy(energy, options, protocol, d, 32) for d in (0, 1, 7)}
            base = choices[0]
            match = original.pop((tuple(labels), name))
            assert base['formats'] == match['choices'] and base['payload'] == match['payload']
            for delay, decision in choices.items():
                entry = totals[f'{name}/{delay}']
                entry['rows'] += 1
                for field in ('payload', 'peak', 'copy_peak'):
                    entry[field] += decision[field]
                    entry[field + '_max'] = max(entry[field + '_max'], decision[field])
                    entry[field + '_wins'] += decision[field] < base[field]
                    entry[field + '_losses'] += decision[field] > base[field]
            data.append(dict(labels=labels, fixture=name, choices=choices))
    assert len(data) == 960 and not original
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(totals=totals, data=data), sort_keys=True))
    print('TOTALS', json.dumps(totals, sort_keys=True))


if __name__ == '__main__':
    main()
