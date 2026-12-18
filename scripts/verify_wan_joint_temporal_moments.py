"""Independently verify joint moment equality and receiving choices."""

import argparse
from decimal import localcontext
import gzip
import json
from pathlib import Path

from audit_wan_joint_temporal_cells import DIVISORS, captured_cases
from contrast_operand_lowering import INPUT, transform
from verify_wan_joint_temporal_decisions import accept, accumulate, decode, packets, patch, received


def verify_moments(old, new, code, grain, family):
    q, common = decode(code)
    count = 0
    for left, right, decoded in zip(old, new, q, strict=True):
        for start in range(0, len(left), grain):
            a, b = left[start:start + grain], right[start:start + grain]
            assert sum(a) == sum(b)
            if family == 'ramp':
                assert sum(i * x for i, x in enumerate(a)) == sum(i * x for i, x in enumerate(b))
            elif family == 'l1':
                c = decoded[start:start + grain]
                assert sum(abs((x << common) - q) for x, q in zip(a, c, strict=True)) == sum(
                    abs((y << common) - q) for y, q in zip(b, c, strict=True))
            count += 1
    return count


def admission(candidate, reference):
    return {str(k): sum(int(accept(v, reference, k)) * bit for v, bit in zip(candidate, (1, 2), strict=True))
            for k in DIVISORS}


def check_release_tables(record):
    count = 0
    for key, expected in (('archived_view', record['old_sources']), ('augmented_view', record['all_sources'])):
        for views in record[key].values():
            assert views['frame']['72'] == views['packet']['72']
            for timeline in views.values():
                last = {str(d): 0 for d in DIVISORS}
                bits = 0
                for tick in sorted(timeline, key=int):
                    entry = timeline[tick]
                    assert entry['bits'] >= bits
                    for d, field in entry['budgets'].items():
                        assert last[d] <= field['safe'] <= expected and field['safe_both'] <= field['safe']
                        last[d] = field['safe']
                        count += 1
                    bits = entry['bits']
    return count


def verify_case(raw, weights, scale, record, totals):
    native = raw, transform(INPUT, raw)
    code = tuple(packets(x) for x in native)
    peak = max(1, max(abs(x) for row in raw for x in row))
    factor = peak << scale
    exponent = -(peak.bit_length() + scale)
    candidates = []
    for route, encoded in zip(('direct', 'winograd'), code, strict=True):
        q, unit = decode(encoded)
        candidates.append(received(accumulate(weights[route], q, 256, exponent - unit), factor << unit))
    origin = received(accumulate(weights['direct'], raw, 128, exponent), factor)
    original_menu = admission(candidates, origin)
    assert original_menu == record['original']
    visited = {raw: original_menu}
    for witness in record['witnesses']:
        grain, family = witness['grain'], witness['family']
        for point in witness['samples']:
            src = patch(raw, point['endpoint'], record['shift'])
            alt = src, transform(INPUT, src)
            for a, b, q in zip(native, alt, code, strict=True):
                assert packets(b) == q
                totals['group_equalities'] += verify_moments(a, b, q, grain, family)
            if src not in visited:
                ref = received(accumulate(weights['direct'], src, 128, exponent), factor)
                visited[src] = admission(candidates, ref)
            assert visited[src] == point['menus']
            totals['endpoints'] += 1
            totals['receiving_masks'] += len(DIVISORS)
    totals['receiving_masks'] += len(DIVISORS)
    totals['distinct_wide_evaluations'] += len(visited)
    totals['release_invariants'] += check_release_tables(record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(gzip.decompress(args.report.read_bytes()))
    totals = dict(group_equalities=0, endpoints=0, receiving_masks=0, distinct_wide_evaluations=0, release_invariants=0)
    with localcontext() as context:
        context.prec = 70
        for (meta, raw, weights, scale), record in zip(captured_cases(), report['records'], strict=True):
            assert all(value == record[key] for key, value in meta.items())
            verify_case(raw, weights, scale, record, totals)
    assert totals['group_equalities'] == sum(r['verified_moments'] for r in report['records'])
    args.output.write_text(json.dumps(totals, indent=2) + '\n')


if __name__ == '__main__':
    main()
