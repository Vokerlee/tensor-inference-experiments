"""Measure reference credit from partial exact outputs and panel ordering."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

from audit_sana_gated_carrier import (
    CHANNELS, CODEBOOKS, EXTRA, GRID_BITS, PANEL, RAW_BYTES, finite_carrier, native_rows,
)
from contrast_operand_lowering import round_binary


UNIT = -2 * GRID_BITS - EXTRA
SIZE = {name: size for name, size, _ in CODEBOOKS} | {'bf16': RAW_BYTES}
PANELS = CHANNELS // PANEL
SAMPLE_SIZES = (16, 64)
DIVISOR = 256


def contributions(gate, source, skip):
    output = []
    for g, x, s in zip(gate, source, skip, strict=True):
        product = round_binary((g*x) << EXTRA, UNIT, 8, -133)
        result = round_binary(product + (s << (GRID_BITS+EXTRA)), UNIT, 8, -133)
        output.append(result*result)
    return output


def choose(packets, order, early_by_panel):
    assert sorted(order) == list(range(len(packets)))
    assert len(early_by_panel) == len(packets)
    remaining = sum(early_by_panel)
    seen = spent = cost = 0
    formats = [''] * len(packets)
    charges = []
    for i in order:
        reference, errors = packets[i]
        assert 0 <= early_by_panel[i] <= reference
        remaining -= early_by_panel[i]
        seen += reference
        credit = seen + remaining
        name = min((name for name, error in errors.items()
                    if spent + DIVISOR**2 * error <= credit),
                   key=lambda name: (SIZE[name], errors[name], name))
        formats[i] = name
        cost += SIZE[name]
        spent += DIVISOR**2 * errors[name]
        charges.append(credit)
        assert spent <= credit
    assert remaining == 0 and spent <= seen
    assert all(a <= b for a,b in zip(charges, charges[1:]))
    return cost, spent, formats


def blocks(values):
    return [sum(values[i:i+PANEL]) for i in range(0, CHANNELS, PANEL)]


def ranks(values):
    return sorted(range(len(values)), key=lambda i: (-values[i],i))


def sample(energy, order, count):
    selected = order[:count]
    assert len(set(selected)) == count
    bins = [0] * PANELS
    for i in selected:
        bins[i//PANEL] += energy[i]
    return bins


def frozen():
    path = Path(__file__).resolve().parents[1] / '2026-12-18-sana-prefix-allocation/evidence.zip'
    payload = path.read_bytes()
    with ZipFile(io.BytesIO(payload)) as archive:
        rows = json.loads(gzip.decompress(archive.read('report.json.gz')))['data'][str(DIVISOR)]
    return {(r['call'], r['row']): (r['prices']['0'], r['final']) for r in rows}, sha256(payload).hexdigest()


def summarize():
    expected, fingerprint = frozen()
    assert len(expected) == 896
    totals = defaultdict(lambda: defaultdict(int))
    data = []
    natural = list(range(PANELS))
    zeros = [0] * PANELS
    fixed = [i*73 % CHANNELS for i in range(CHANNELS)]
    assert len(set(fixed)) == CHANNELS
    for key, gate, source, skip in native_rows():
        energy = contributions(gate, source, skip)
        skip_score = [x*x for x in skip]
        gates = [g*g for g in gate]
        truth = blocks(energy)
        packets = []
        for j in range(0, CHANNELS, PANEL):
            span = slice(j, j+PANEL)
            reference, errors = finite_carrier(source[span], gate[span], skip[span])
            assert reference == truth[j//PANEL]
            packets.append((reference, errors))
        original, lower_bound = expected.pop(key)
        base = choose(packets, natural, zeros)
        assert list(base) == original and lower_bound <= base[0]
        record = {}
        def log(name, order, early):
            cost, error, formats = choose(packets, order, early)
            assert lower_bound <= cost
            stats = totals[name]
            stats['rows'] += 1
            stats['total_bytes'] += cost
            stats['less'] += cost < base[0]
            stats['more'] += cost > base[0]
            stats['early_units_ppm'] += sum(early)*10**6 // max(1,sum(truth))
            record[name] = dict(bytes=cost, scaled_error=error, formats=formats, order=order, early=early)
        log('native_order', natural, zeros)
        for label, scores in [('gate', blocks(gates)), ('skip', blocks(skip_score)), ('oracle', truth)]:
            log(f'order/{label}', ranks(scores), zeros)
        for count in SAMPLE_SIZES:
            for label, order in [('fixed', fixed), ('gate', ranks(gates)), ('skip', ranks(skip_score)),
                                 ('oracle', ranks(energy))]:
                log(f'sample/{count}/{label}', natural, sample(energy, order, count))
        data.append(dict(call=key[0], row=key[1], reference=sum(truth),
                         lower_bound=lower_bound, results=record))
    assert not expected and len(data) == 896
    return dict(summary=totals, data=data, parent_sha256=fingerprint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    outcomes = summarize()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_bytes(gzip.compress(json.dumps(outcomes, separators=(',', ':'), sort_keys=True).encode(),mtime=0))
    print('TOTALS', json.dumps(outcomes['summary'], sort_keys=True))


if __name__ == '__main__':
    main()
