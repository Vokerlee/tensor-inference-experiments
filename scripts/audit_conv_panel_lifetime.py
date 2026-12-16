"""Independently replay panel transfer, state and prefetch service."""

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import product
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'data/conv-panel-lifetime-20261216/protocol.json'
LABELS = ('mode', 'format', 'stripe', 'calls', 'cohort', 'consumer', 'preparation')


def trace(decision, settings, panels, sites):
    route, fmt, stripe, calls, chunk, consumer, method = decision
    units = stripe * calls
    block = settings['formats'][fmt]
    if route == 'direct':
        weights, additions, materialized = 27 * block, 0, 27 * block * 256
    elif route == 'spatial':
        weights, additions, materialized = 48 * block, 0, 48 * block * 256
    else:
        weights, additions, materialized = 48 * block, settings['operations_per_mixed_panel'], 80 * block * 256
    steps = [defaultdict(int) for _ in range(units // chunk + 4)]
    accumulator = 0
    for cohort, offset in enumerate(range(0, units, chunk)):
        for _ in range(chunk):
            accumulator += int(route == 'mix')
            full = accumulator == settings['threshold_units_per_panel']
            if full:
                accumulator = 0
            # Counts from full 2x2 spatial neighborhoods at K128. By
            # default all three temporal sites use spatial contractions.
            if route == 'direct':
                i, r, a = 324, 12, 0
            elif full:
                i, r, a = 112, 80, 136
            else:
                i, r, a = 144, 48, 72
            steps[cohort]['read'] += i
            steps[cohort + 1]['matrix'] += 2 * i
            steps[cohort + 2]['read'] += 2 * r
            steps[cohort + 3]['inverse'] += a
            steps[cohort + 4]['read'] += 24
            steps[cohort + 4]['published'] += 12
            for time in (cohort, cohort + 1):
                steps[time]['arg'] += i * 256
            for t, n in ((cohort + 1, r), (cohort + 2, r), (cohort + 3, 12)):
                for time in (t, t + 1):
                    steps[time]['result'] += n * 512
    assert accumulator == 0
    peak_args = max(row['arg'] for row in steps)
    elapsed, begins, free_link = weights + additions, 0, 0
    arg, ret = 0, 0
    first = None
    for stripe_index in range(sites // stripe):
        held = 0
        for order_index in range(panels):
            starts_next = order_index < panels - 1
            # At a stripe boundary the next stripe starts with the
            # same panel and can reuse its resident weight state.
            use_double = (starts_next and method == 'prefetch' and
                          materialized * 2 + peak_args <= settings['argument_bytes'])
            arg = max(arg, materialized + (materialized if use_double else 0) + peak_args)
            future_io, future_alu = (weights, additions) if starts_next else (0, 0)
            begins += int(use_double)
            for row in steps:
                news = row['published']
                end = order_index == panels - 1
                link = row['read']
                if news and end and consumer == 'backed_stripe':
                    link += news * order_index * 2
                time = max(link, row['matrix'], row['inverse'])
                if use_double and future_io:
                    paid = min(future_io, time - link)
                    free_link += paid
                    future_io -= paid
                elif use_double:
                    paid = min(future_alu, time - row['inverse'])
                    free_link += paid
                    future_alu -= paid
                elapsed += time
                new_hold = news if not end and consumer == 'resident_stripe' else 0
                free_hold = news * order_index if end and consumer == 'resident_stripe' else 0
                held += new_hold
                ret = max(ret, row['result'] + 512 * held)
                held -= free_hold
                if first is None and news and (consumer == 'panel_ready' or end):
                    first = elapsed
            elapsed += future_io + future_alu
        assert held == 0
    return dict(elapsed=elapsed, first_ready=first, argument_peak=arg, result_peak=ret,
                reloads=1 + (sites // stripe) * (panels - 1), prefetches=begins, hidden=free_link,
                fits=arg <= settings['argument_bytes'] and ret <= settings['result_bytes'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    frozen = PROTOCOL.read_bytes()
    spec = json.loads(frozen)
    parent = (ROOT / spec['parent']).read_bytes()
    assert sha256(parent).hexdigest() == spec['parent_sha256']
    with zipfile.ZipFile(io.BytesIO(parent)) as archived:
        shape = json.loads(archived.read('projection.json'))['call']['output_shape']
    assert shape == [1, 1024, 3, 8, 8]
    panels, sites = shape[1] // 128, shape[3] * shape[4] // 4
    expected = {key for key in product(('direct', 'spatial', 'mix'), spec['formats'], spec['stripe_sites'],
                                      spec['calls'], spec['cohort_sizes'], spec['consumers'], spec['preparation'])
                if key[2] * key[3] % key[4] == 0}
    winners = {}
    count = fit = 0
    corruption_examples = ()
    with (args.directory / 'cases.jsonl').open(encoding='utf-8') as rows:
        for line in rows:
            row = json.loads(line)
            key = tuple(row[name] for name in LABELS)
            expected.remove(key)
            truth = trace(key, spec, panels, sites)
            assert all(row[field] == value for field, value in truth.items()), (key, row, truth)
            count += 1
            if row['consumer'] == 'resident_stripe' and row['fits']:
                assert (panels - 1) * row['stripe'] * row['calls'] * 12 * 512 <= spec['result_bytes']
            if row['fits']:
                fit += 1
                label = (row['format'], row['calls'], row['consumer'], row['mode'])
                incumbent = winners.get(label)
                if incumbent is None or (row['elapsed'], row['first_ready']) < (incumbent['elapsed'], incumbent['first_ready']):
                    winners[label] = row
            if not corruption_examples:
                corruption_examples = ('elapsed', 'result_peak', 'hidden')
                for field in corruption_examples:
                    broken = dict(row, **{field: row[field] + 1})
                    assert any(broken[name] != value for name, value in truth.items())
    assert not expected
    summary = dict(cases=count, fits=fit, corruptions_rejected=corruption_examples,
                   protocol_sha256=sha256(frozen).hexdigest(), winner_rows=[winners[key] for key in sorted(winners)])
    (args.directory / 'audit.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Verified {count} panel schedules with {fit} fitting cases', flush=True)


if __name__ == '__main__':
    main()
