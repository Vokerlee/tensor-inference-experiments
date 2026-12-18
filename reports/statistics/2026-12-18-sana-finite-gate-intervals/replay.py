"""Sharp endpoint certificates across two BF16 roundings."""

import argparse
from bisect import bisect_left
from collections import defaultdict
import json
from pathlib import Path

from audit_sana_gated_carrier import (
    CHANNELS, CODEBOOKS, EXTRA, GRID_BITS, PANEL, RAW_BYTES, finite_carrier,
    native_rows, packet_options, select,
)
from contrast_operand_lowering import round_binary


UNIT = -2 * GRID_BITS - EXTRA
DIVISORS = (128, 256)


def receiver(source, gate, skip, common):
    product = (source * gate) << (EXTRA - common)
    offset = skip << (GRID_BITS + EXTRA)
    return round_binary(round_binary(product, UNIT, 8, -133) + offset, UNIT, 8, -133)


def cell(numerical, levels, parity, spacing):
    pos = bisect_left(levels, numerical)
    assert levels[pos] == numerical
    odd = parity[abs(numerical)]
    lo, hi = -(-levels[0] // spacing), levels[-1] // spacing
    if pos:
        middle = levels[pos - 1] + numerical
        lo = max(lo, -(-middle // (2 * spacing)) + int(odd and middle % (2 * spacing) == 0))
    if pos + 1 < len(levels):
        middle = numerical + levels[pos + 1]
        hi = min(hi, middle // (2 * spacing) - int(odd and middle % (2 * spacing) == 0))
    return lo, hi


def controls():
    book = CODEBOOKS[0][2]
    for shift in (-2, -1, 0, 1, 2):
        common = max(0, -shift)
        pos = [x << (shift + common) for x in book.codes]
        levels = [-x for x in reversed(pos[1:])] + pos
        parity = {x: j % 2 for j, x in enumerate(pos)}
        spacing = 1 << common
        values = list(range(-(-levels[0] // spacing), levels[-1] // spacing + 1))
        codes = book.codes_on_lattice(values, shift, common)
        for word in set(codes):
            found = [x for x, q in zip(values, codes, strict=True) if q == word]
            assert cell(word, levels, parity, spacing) == (min(found), max(found))


def signed_summary(values, codes, spacing, levels, group_width):
    """Two signed byte slots per group, on a scale-derived residual grid."""
    gap = max(b-a for a, b in zip(levels, levels[1:]))
    radius = (gap + 1) // 2
    quantum = max(1, (radius + 126) // 127)
    ranges = []
    for i in range(0, len(values), group_width):
        block = slice(i, i + group_width)
        residual = [x*spacing-q for x,q in zip(values[block], codes[block], strict=True)]
        low, high = min(residual)//quantum, -(-max(residual)//quantum)
        assert -127 <= low <= high <= 127
        ranges.append((low*quantum, high*quantum))
    return ranges


def packet(values, gate, skip):
    ref = [receiver(x, g, s, 0) for x, g, s in zip(values, gate, skip, strict=True)]
    reference = sum(x*x for x in ref)
    options = []
    for name, cost, book in CODEBOOKS:
        shift = book.cover(max(map(abs, values)))
        common = max(0, -shift)
        spacing = 1 << common
        positive = [x << (shift + common) for x in book.codes]
        levels = [-x for x in reversed(positive[1:])] + positive
        parity = {x: j % 2 for j, x in enumerate(positive)}
        codes = book.codes_on_lattice(values, shift, common)
        lo_hi = {word: cell(word, levels, parity, spacing) for word in set(codes)}
        summaries = signed_summary(values, codes, spacing, levels, 32)
        from_summary = defaultdict(int)
        actual = 0
        separate = defaultdict(int)
        joint = defaultdict(int)
        distinguished = constant = 0
        for i, (x, q, g, s, y) in enumerate(zip(values, codes, gate, skip, ref, strict=True)):
            lo, hi = lo_hi[q]
            assert lo <= x <= hi
            a, b = sorted((receiver(lo, g, s, 0), receiver(hi, g, s, 0)))
            c = receiver(q, g, s, common)
            least, greatest = summaries[i//32]
            left = max(lo, -(-(q + least) // spacing))
            right = min(hi, (q + greatest) // spacing)
            assert left <= x <= right
            smaller, larger = sorted((receiver(left, g, s, 0), receiver(right, g, s, 0)))
            assert a <= smaller <= y <= larger <= b
            assert a <= y <= b
            a_error, b_error = (a - c)**2, (b - c)**2
            d = max(a_error, b_error)
            lower = 0 if a <= 0 <= b else min(a*a, b*b)
            actual += (y-c)**2
            distinguished += a != b
            constant += a == b == c
            for divisor in DIVISORS:
                limit = divisor**2
                coupled = max(limit*a_error-a*a, limit*b_error-b*b)
                bound = limit*d-lower
                assert limit*(y-c)**2-y*y <= coupled <= bound
                separate[divisor] += bound
                joint[divisor] += coupled
                refined = max(limit*(u-c)**2-u*u for u in (smaller, larger))
                assert limit*(y-c)**2-y*y <= refined <= coupled
                from_summary[divisor] += refined
        options.append(dict(name=name, cost=cost, actual=actual, separate=dict(separate),
                            joint=dict(joint), refined=dict(from_summary), constant=constant, distinguished=distinguished))
    options.append(dict(name='bf16', cost=RAW_BYTES, actual=0,
                        separate={d: -reference for d in DIVISORS},
                        joint={d: -reference for d in DIVISORS}, refined={d: -reference for d in DIVISORS}, constant=PANEL, distinguished=0))
    return reference, options


def cost_row(packets, divisor, method):
    account, cost, error = 0, 0, 0
    selected, tight = [], 0
    for reference, options in packets:
        def score(item):
            if method == 'exact':
                return divisor**2 * item['actual'] - reference
            return item[method][divisor]
        def paid(item):
            return item['cost'] + (8 if method == 'refined' and item['name'] != 'bf16' else 0)
        chosen = min((o for o in options if account + score(o) <= 0),
                     key=lambda o: (paid(o), score(o), o['name']))
        tight += chosen['joint'][divisor] < chosen['separate'][divisor]
        selected.append(chosen['name'])
        account += score(chosen)
        cost += paid(chosen)
        error += chosen['actual']
    return cost, error, selected, tight


def exact_offline(packets, divisor):
    """Minimum payload with full knowledge and the same final error budget."""
    combinations = {0: 0}
    for _, options in packets:
        next_costs = {}
        for payload, error in combinations.items():
            for option in options:
                new = payload + option['cost']
                amount = error + option['actual']
                if amount < next_costs.get(new, amount + 1):
                    next_costs[new] = amount
        combinations = next_costs
    budget = sum(ref for ref, _ in packets)
    return min(i for i, err in combinations.items() if divisor**2 * err <= budget)


def update(summary, label, cost, error, reference, divisor, base):
    record = summary[label]
    record['rows'] += 1
    record['bytes'] += cost
    record['violations'] += error is not None and divisor**2 * error > reference
    record['bytes_lower'] += cost < base
    record['bytes_higher'] += cost > base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    controls()
    summary = defaultdict(lambda: defaultdict(int))
    data = []
    for (call, row), gates, values, skips in native_rows():
        intervals, real = [], []
        for j in range(0, CHANNELS, PANEL):
            span = slice(j, j+PANEL)
            x, g, s = values[span], gates[span], skips[span]
            result = packet(x, g, s)
            reference, existing = finite_carrier(x, g, s)
            assert result[0] == reference
            assert {x['name']: x['actual'] for x in result[1]} == existing
            intervals.append(result)
            real.append(packet_options(x, g, s, 'raw_axis'))
        reference = sum(ref for ref, _ in intervals)
        row_result = {}
        for div in DIVISORS:
            baseline = select(real, div, 'range', False)
            base = sum(item[0] for item in baseline)
            actuals = [{o['name']: o['actual'] for o in options} for _, options in intervals]
            error = sum(a[x[1]] for a, x in zip(actuals, baseline, strict=True))
            update(summary, f'{div}/range', base, error, reference, div, base)
            comparison = {'range': [base, error, [x[1] for x in baseline]]}
            for method in ('separate', 'joint', 'refined', 'exact'):
                cost, error, choices, tighter = cost_row(intervals, div, method)
                assert div**2 * error <= reference
                update(summary, f'{div}/{method}', cost, error, reference, div, base)
                comparison[method] = [cost, error, choices, tighter]
            offline = exact_offline(intervals, div)
            assert offline <= min(comparison[x][0] for x in ('separate', 'joint', 'refined', 'exact'))
            update(summary, f'{div}/offline', offline, None, reference, div, base)
            comparison['offline'] = offline
            row_result[str(div)] = comparison
        data.append(dict(call=call, row=row, reference=reference, choices=row_result))
    assert len(data) == 896
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(summary=summary, data=data), sort_keys=True))
    print('TOTALS', json.dumps(summary, sort_keys=True))


if __name__ == '__main__':
    main()
