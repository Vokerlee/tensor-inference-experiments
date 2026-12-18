"""Reprice committed error with finite counters and no retained BF16 operands."""

import argparse
from bisect import bisect_left
from collections import defaultdict
from hashlib import sha256
import importlib.util
import io
import json
from math import fsum, sqrt
from pathlib import Path
from zipfile import ZipFile

from ltx_silu_retention import PROTOCOL, SLOPE_DENOMINATOR, load_vectors, slope_bound


def parent():
    path = Path(__file__).resolve().parents[1] / '2026-12-18-ltx-reveal-window/replay.py'
    module = importlib.util.module_from_spec(importlib.util.spec_from_file_location('reveal', path))
    assert module.__spec__.loader is not None
    module.__spec__.loader.exec_module(module)
    return module


def frozen_rows():
    path = Path(__file__).resolve().parents[1] / '2026-12-18-ltx-reveal-window/evidence.zip'
    frozen = path.read_bytes()
    assert sha256(frozen).hexdigest() == 'ee3ce0eba8ed6911f4eaaf2c291e8ac689f1ee85af5da74d80436bacdb26776f'
    with ZipFile(io.BytesIO(frozen)) as archive:
        records = json.loads(archive.read('report.json'))['data']
    return {(tuple(case['labels']), case['fixture']): case['choices']['0'] for case in records}


def charge(terms, energy, factor):
    return sum(weight * slope_bound('prefix', top, shift, energy, factor)**2
               for weight, top, shift in terms)


def savings(terms, current, edges, factor, quantum):
    totals = [0] * len(edges)
    updates = 0
    for weight, top, shift in terms:
        if not weight or top <= 0:
            continue
        previous = slope_bound('prefix', top, shift, current, factor)
        if previous == 14:
            continue
        # The strongest qualifying cap ever applicable is tested last.
        for cap, numerator in ((2, 28), (1, 21), (0, 14)):
            if numerator >= previous or cap <= shift:
                continue
            divisor = (cap - shift)**2
            threshold = (factor * top**2 + divisor - 1) // divisor
            assert threshold > current
            slot = bisect_left(edges, threshold)
            if slot >= len(edges):
                break
            reduction = weight * (previous**2 - numerator**2)
            totals[slot] += reduction
            previous = numerator
            updates += 1
    return tuple(value // quantum for value in totals), updates


def run(energy, options, protocol, variant):
    width, count = protocol['panel'], protocol['channels']
    exact = 2 * width
    sizes = [width//2+1, width+1, exact]
    epsilon = protocol['epsilon_denominator']
    factor = 4 * count * epsilon
    penalty = epsilon * 32**2
    # Charge unit comes from the first observed energy only. Keep at least
    # twenty fractional bits relative to the first admissible charge.
    first_limit = max(1, energy[1] * SLOPE_DENOMINATOR**2 // penalty)
    quantum = 1 << max(0, first_limit.bit_length() - 21)
    # Quarter-octave-like linear steps within each factor of two.
    edges = [energy[1] * j // 4 << octave for octave in range(3) for j in (5, 6, 7, 8)]
    bins = [0] * len(edges)
    balance = total = bounds_peak = raw_peak = updates = counter_reads = 0
    retained, choices, errors = [], [], []
    for i, entries in enumerate(options):
        now = energy[i+1]
        overhead = (4 * len(bins) if variant == 'bins' and retained else 0)
        raw_peak = max(raw_peak, total + exact)
        bounds_peak = max(bounds_peak, total + exact + overhead)
        if variant == 'bins':
            for index in range(bisect_left(edges, now + 1)):
                if bins[index]:
                    counter_reads += 1
                    balance -= bins[index] * quantum
                    bins[index] = 0
            assert balance >= 0
        elif variant == 'exact':
            balance = sum(charge(terms, now, factor) for terms in retained)
        assert not retained or balance >= sum(charge(terms, now, factor) for terms in retained)
        choice, error = 2, 0
        for index, (terms, actual) in enumerate(entries):
            inc = charge(terms, now, factor)
            if variant == 'bins':
                inc = (inc + quantum - 1) // quantum * quantum
            if (balance + inc) * penalty <= now * SLOPE_DENOMINATOR**2:
                choice, error = index, actual
                balance += inc
                if variant == 'bins':
                    table, new_updates = savings(terms, now, edges, factor, quantum)
                    for slot, reduction in enumerate(table):
                        bins[slot] += reduction
                        assert 0 <= bins[slot] < 2**32
                    updates += new_updates
                retained.append(terms)
                break
        if variant == 'bins':
            bounds_peak = max(bounds_peak, total + exact + (4 * len(bins) if retained else 0))
        choices.append(choice)
        errors.append(error)
        total += sizes[choice]
    raw_peak = max(raw_peak, total + exact)
    # The last panel never needs a future adjustment. Retire the table
    # before its arrival because no more format choices are made.
    bounds_peak = max(bounds_peak, total + exact)
    assert bounds_peak >= raw_peak
    rms = sqrt(fsum(errors) / count)
    assert rms <= 1/32 + 1e-12
    return dict(payload=total, peak=raw_peak, paid_peak=bounds_peak, rms=rms,
                formats=choices, updates=updates, counter_reads=counter_reads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_bytes())
    original = frozen_rows()
    module = parent()
    summary = defaultdict(lambda: defaultdict(int))
    data = []
    for labels, row in load_vectors(protocol):
        for name, fixture in protocol['fixtures'].items():
            energy, options = module.observations(row, fixture, protocol)
            choices = {variant: run(energy, options, protocol, variant)
                       for variant in ('immediate', 'exact', 'bins')}
            base = choices['immediate']
            prior = original.pop((tuple(labels), name))
            assert base['formats'] == prior['formats'] and base['peak'] == prior['peak']
            for variant, result in choices.items():
                stat = summary[f'{name}/{variant}']
                stat['rows'] += 1
                for field in ('payload', 'peak', 'paid_peak'):
                    stat[field] += result[field]
                    stat[field + '_wins'] += result[field] < base[field]
                    stat[field + '_losses'] += result[field] > base[field]
                stat['updates'] += result['updates']
                stat['counter_reads'] += result['counter_reads']
            data.append(dict(labels=labels, fixture=name, choices=choices))
    assert not original and len(data) == 960
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(summary=summary, data=data), sort_keys=True))
    print('TOTALS', json.dumps(summary, sort_keys=True))


if __name__ == '__main__':
    main()
