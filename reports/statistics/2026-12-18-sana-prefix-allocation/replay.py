"""Measure how much of a finite allocation gap is caused by prefix constraints."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

from audit_sana_gated_carrier import CHANNELS, CODEBOOKS, PANEL, RAW_BYTES, finite_carrier, native_rows

PRICES = (0, 64, 128, 256, 512, 1024, 2048, 4096)
DIVISORS = (128, 256)
SIZE = {name: cost for name, cost, _ in CODEBOOKS} | {'bf16': RAW_BYTES}


@dataclass(frozen=True)
class Option:
    name: str
    cost: int
    error: int


def offline(packets, divisor, require_prefix):
    states = {0: 0}
    budget = 0
    for reference, options in packets:
        budget += reference
        next_states = {}
        for payload, used in states.items():
            for option in options:
                total_payload = payload + option.cost
                total_error = used + divisor**2 * option.error
                if require_prefix and total_error > budget:
                    continue
                if total_error < next_states.get(total_payload, total_error + 1):
                    next_states[total_payload] = total_error
        states = next_states
    return min(cost for cost, error in states.items() if error <= budget)


def greedy(packets, divisor, price=0, preferred=None, initial_credit=0):
    """Use only received prefix credit and exact errors for the current panel."""
    used = budget = cost = 0
    choices = []
    for index, (reference, options) in enumerate(packets, start=1):
        budget += reference
        # The projection extrapolates only the observed prefix reference norm.
        # It ranks candidates. The actual constraint uses earned budget alone.
        scaled_projection = max(1, initial_credit * index, budget * len(packets))
        timely = [o for o in options if used + divisor**2 * o.error <= max(budget, initial_credit)]
        if preferred is not None:
            selection = next((o for o in timely if o.name == preferred),
                             next(o for o in timely if o.name == 'bf16'))
        else:
            selection = min(timely, key=lambda o: (
                scaled_projection * o.cost + index * price * divisor**2 * o.error,
                o.error, o.name))
        used += divisor**2 * selection.error
        cost += selection.cost
        choices.append(selection.name)
        assert used <= max(budget, initial_credit)
    assert used <= budget
    return [cost, used, choices]


def controls():
    a = (Option('narrow', 1, 1), Option('bf16', 2, 0))
    b = (Option('narrow', 1, 0), Option('bf16', 2, 0))
    assert offline([(0, a), (1, b)], 1, True) == 3
    assert offline([(0, a), (1, b)], 1, False) == 2
    first = (Option('narrow', 4, 1), Option('bf16', 5, 0))
    last = (Option('narrow', 1, 1), Option('bf16', 5, 0))
    cases = [(1, first), (0, last)]
    assert greedy(cases, 1)[0] == 9
    assert offline(cases, 1, True) == offline(cases, 1, False) == 6
    assert greedy(cases, 1, price=2)[0] == 6


def frozen():
    path = Path(__file__).resolve().parents[1] / '2026-12-18-sana-finite-gate-intervals/evidence.zip'
    payload = path.read_bytes()
    assert sha256(payload).hexdigest() == '0a106c2144135656be70fbe64f1fc50429b1fe7f26b1d77b5b475fc474398fdb'
    with ZipFile(io.BytesIO(payload)) as archive:
        rows = json.loads(archive.read('report.json'))['data']
    return {(r['call'], r['row']): r['choices'] for r in rows}


def evaluate():
    original = frozen()
    data = defaultdict(list)
    for (call, row), gates, values, skips in native_rows():
        packets = []
        for j in range(0, CHANNELS, PANEL):
            span = slice(j, j+PANEL)
            reference, errors = finite_carrier(values[span], gates[span], skips[span])
            options = [Option(name, SIZE[name], error) for name, error in errors.items()]
            packets.append((reference, options))
        saved = original.pop((call, row))
        full = sum(reference for reference, _ in packets)
        rounded = 1 << (full.bit_length()-1) if full else 0
        for divisor in DIVISORS:
            prices = {p: greedy(packets, divisor, price=p) for p in PRICES}
            early_full = {p: greedy(packets, divisor, price=p, initial_credit=full) for p in PRICES}
            early_dyadic = {p: greedy(packets, divisor, price=p, initial_credit=rounded) for p in PRICES}
            formats = {f: greedy(packets, divisor, preferred=f) for f in SIZE}
            prefix = offline(packets, divisor, True)
            final = offline(packets, divisor, False)
            compare = saved[str(divisor)]
            assert final == compare['offline']
            assert prices[0] == [compare['exact'][0], divisor**2 * compare['exact'][1], compare['exact'][2]]
            assert final <= prefix <= min(r[0] for r in prices.values())
            assert prefix <= min(r[0] for r in formats.values())
            assert final <= min(row[0] for row in early_full.values())
            assert final <= min(row[0] for row in early_dyadic.values())
            data[divisor].append(dict(call=call, row=row, prefix=prefix, final=final,
                                      prices=prices, formats=formats, early_full=early_full, early_dyadic=early_dyadic))
    assert not original and all(len(rows) == 896 for rows in data.values())
    return data


def summaries(data):
    totals = defaultdict(lambda: defaultdict(int))
    for divisor, rows in data.items():
        seen = defaultdict(list)
        for row in rows:
            seen[row['call']].append(row)
        for call, held in seen.items():
            learning = [r for key, block in seen.items() if key != call for r in block]
            price = min(PRICES, key=lambda p: sum(r['prices'][p][0] for r in learning))
            fmt = min(SIZE, key=lambda f: sum(r['formats'][f][0] for r in learning))
            early_prices = {key: min(PRICES, key=lambda p: sum(r[key][p][0] for r in learning))
                            for key in ('early_full', 'early_dyadic')}
            for row in held:
                row['held_price'], row['held_format'] = price, fmt
                base = row['prices'][0][0]
                costs = {'exact_greedy': base,
                         'held_price': row['prices'][price][0],
                         'held_format': row['formats'][fmt][0],
                         'full_prefix': row['prefix'], 'final_only': row['final']}
                costs.update({key: row[key][p][0] for key, p in early_prices.items()})
                costs.update({key + '_greedy': row[key][0][0] for key in early_prices})
                row['early_prices'] = early_prices
                for name, cost in costs.items():
                    entry = totals[f'{divisor}/{name}']
                    entry['rows'] += 1
                    entry['bytes'] += cost
                    entry['better_than_greedy'] += cost < base
                    entry['worse_than_greedy'] += cost > base
                totals[f'{divisor}/selected_prices'][str(price)] += 1
                for key, selected in early_prices.items():
                    totals[f'{divisor}/{key}_prices'][str(selected)] += 1
                totals[f'{divisor}/selected_formats'][fmt] += 1
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    controls()
    data = evaluate()
    totals = summaries(data)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_bytes(gzip.compress(json.dumps(dict(summary=totals, data=data), sort_keys=True, separators=(',', ':')).encode(), mtime=0))
    print('TOTALS', json.dumps(totals, sort_keys=True))


if __name__ == '__main__':
    main()
