"""Independently replay exact packet energies, code streams and finite menus."""

import argparse
from decimal import Decimal, localcontext
import gzip
from itertools import combinations
import json
from pathlib import Path

from audit_wan_joint_temporal_cells import DIVISORS, GRID, captured_cases
from contrast_operand_lowering import INPUT, transform
from verify_wan_joint_temporal_decisions import accept, accumulate, decode, packets, patch, received


def products(rows, grain):
    values = []
    for start in range(0, len(rows[0]), grain):
        stripe = [row[start:start + grain] for row in rows]
        grams = [sum(x * y for x, y in zip(a, b, strict=True)) for a, b in combinations(stripe, 2)]
        energies = [sum(x*x for x in row) for row in stripe]
        sums = [sum(row) for row in stripe]
        first = [sum(i*x for i, x in enumerate(row)) for row in stripe]
        alternating = [sum(row[::2])-sum(row[1::2]) for row in stripe]
        values.append(dict(diagonal=energies, cross=grams, sums=sums, first=first, alternating=alternating))
    return values


def residual(rows, message, grain):
    decoded, shift = decode(message)
    return tuple(tuple(sorted((x << shift) - q for x, q in zip(row[start:start + grain], c[start:start + grain], strict=True)))
                 for row, c in zip(rows, decoded, strict=True) for start in range(0, len(row), grain))


def menu(candidate, receiver):
    return {str(k): sum(int(accept(v, receiver, k)) * bit for v, bit in zip(candidate, (1, 2), strict=True))
            for k in DIVISORS}


def within(norm_squared, low, high):
    value = norm_squared * GRID**2
    error = Decimal('1e-35')
    return Decimal(low) - error <= value <= Decimal(high) + error


def compare_energy(reference, after, code, family, grain, stats):
    expected, actual = products(reference, grain), products(after, grain)
    cross = True
    for a, b in zip(expected, actual, strict=True):
        assert a['diagonal'] == b['diagonal'] and a['sums'] == b['sums']
        stats['packet_energy_checks'] += len(a['diagonal'])
        if family.endswith('position'):
            assert a['first'] == b['first']
        if '-alt-' in family:
            assert a['alternating'] == b['alternating']
        cross = cross and a['cross'] == b['cross']
    if not family.startswith('stream-'):
        assert cross
    if family.endswith('swap'):
        assert residual(reference, code, grain) == residual(after, code, grain)
    return cross


def verify_case(raw, weights, scale, record, totals):
    expansion = record['lattice_expansion']
    raw = tuple(tuple(x << expansion for x in row) for row in raw)
    transformed = transform(INPUT, raw)
    header = packets(raw), packets(transformed)
    peak = max(1, max(abs(x) for row in raw for x in row))
    factor = peak << scale
    exponent = -(peak.bit_length() + scale)
    candidates = []
    for route, coded in zip(('direct', 'winograd'), header, strict=True):
        decoded, common = decode(coded)
        candidates.append(received(accumulate(weights[route], decoded, 256, exponent - common), factor << common))
    visited = {}

    def output(rows):
        if rows not in visited:
            visited[rows] = received(accumulate(weights['direct'], rows, 128, exponent), factor)
        return visited[rows]

    shift = record['shift'] - expansion
    for seed in record['records']:
        start = patch(raw, seed['seed'], shift)
        start_views = start, transform(INPUT, start)
        assert tuple(packets(x) for x in start_views) == header
        initial = output(start)
        assert menu(candidates, initial) == seed['start']
        for w in seed['outcomes']:
            family, grain = w['family'], w['grain']
            for p in w['path']:
                alternate = patch(start, p['endpoint'], shift)
                end_views = alternate, transform(INPUT, alternate)
                grams = []
                for a, b, m in zip(start_views, end_views, header, strict=True):
                    assert packets(b) == m
                    grams.append(compare_energy(a, b, m, family, grain, totals))
                assert all(grams) == p['same_gram']
                resulting = output(alternate)
                assert menu(candidates, resulting) == p['menus']
                signal = sum(x*x for x in resulting)
                for c, name in zip(candidates, ('direct', 'winograd'), strict=True):
                    difference = sum((x-y)**2 for x, y in zip(resulting, c, strict=True))
                    a, b, lo, hi = p['risk'][name]
                    assert within(difference, a, b) and within(signal, lo, hi)
                for k, disjoint in zip(DIVISORS, p['disjoint'], strict=True):
                    if disjoint:
                        gap = sum((a-b)**2 for a, b in zip(initial, resulting, strict=True)).sqrt()
                        bound = sum(x*x for x in initial).sqrt() + signal.sqrt()
                        assert k*gap - bound > Decimal('1e-45')
                        totals['checked_disjoint'] += 1
                totals['endpoints'] += 1
                totals['menu_checks'] += len(DIVISORS)
    totals['distinct_wide_evaluations'] += len(visited)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    doc = json.loads(gzip.decompress(args.report.read_bytes()))
    totals = dict(packet_energy_checks=0, endpoints=0, menu_checks=0, checked_disjoint=0, distinct_wide_evaluations=0)
    with localcontext() as context:
        context.prec = 70
        for (meta, raw, weights, scale), record in zip(captured_cases(), doc['records'], strict=True):
            assert all(value == record[key] for key, value in meta.items())
            verify_case(raw, weights, scale, record, totals)
    args.output.write_text(json.dumps(totals, indent=2) + '\n')


if __name__ == '__main__':
    main()
