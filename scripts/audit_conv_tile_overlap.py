"""Replay finite convolution stage events without importing the scheduler."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
from itertools import product
import json
from math import prod
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'data/conv-tile-overlap-20261216/protocol.json'


def geometry(region, mask, channels, reduction):
    transformed = [axis for axis in range(3) if (mask >> axis) & 1]
    remaining = set(range(3)).difference(transformed)
    sites = prod((region[axis] + 1) // 2 if axis in transformed else region[axis] for axis in range(3))
    width = channels * prod(3 for _ in remaining)
    transform_plane_counts = (1, 4, 16, 64)
    inverse_adds = (0, 4, 24, 112)
    returned = sites * transform_plane_counts[len(transformed)]
    return returned * (-(-width // reduction)), returned, sites * inverse_adds[len(transformed)]


def replay(candidate, case, protocol, call):
    _, _, _, cohort, first, last, numerator = candidate
    total = case['sites_per_call'] * case['calls']
    assert 0 < cohort <= total and total % cohort == 0
    known = geometry((2, 2, 2), first, call['channels'], case['reduction'])
    full = geometry((2, 2, 2), 7, call['channels'], case['reduction'])
    tail = geometry((1, 2, 2), last, call['channels'], case['reduction'])
    epochs = defaultdict(lambda: [0, 0, 0, protocol['argument_reservation_bytes'], 0])
    position = 0
    balance = 0
    for at in range(total // cohort):
        transformed = 0
        for _ in range(cohort):
            balance += numerator
            if balance >= protocol['mix_denominator']:
                transformed += 1
                balance -= protocol['mix_denominator']
            position += 1
        work = tuple(known[i] * (cohort - transformed) + full[i] * transformed + tail[i] * cohort
                     for i in range(3))
        issues, returns, inverse = work
        final_vectors = cohort * 12
        epochs[at][0] += issues
        epochs[at + 1][1] += protocol['array_tokens_per_issue'] * issues
        epochs[at + 2][0] += 2 * returns
        epochs[at + 3][2] += inverse * case['inverse']
        epochs[at + 4][0] += 2 * final_vectors * case['final']
        for index in (at, at + 1):
            epochs[index][3] += issues * 256
        for first_epoch, size in ((at + 1, returns), (at + 2, returns), (at + 3, final_vectors)):
            for index in (first_epoch, first_epoch + 1):
                epochs[index][4] += size * 512
    assert position == total
    return list(epochs[index] for index in range(total // cohort + 4))


def check(candidate, case, protocol, call):
    events = replay(candidate, case, protocol, call)
    duration = sum(max(row[:3]) for row in events)
    argument = max(row[3] for row in events)
    result = max(row[4] for row in events)
    assert candidate[:3] == [duration, argument, result]
    assert argument <= protocol['argument_buffer_bytes'] and result <= protocol['result_buffer_bytes']
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    source = (ROOT / protocol['profile']).read_bytes()
    assert sha256(source).hexdigest() == protocol['profile_sha256']
    original = json.loads(gzip.decompress(source))['geometry']['convolution_calls'][protocol['call_index']]
    report = json.loads((args.directory / 'projection.json').read_bytes())
    assert report['call'] == original and report['protocol_sha256'] == sha256(raw).hexdigest()
    _, outputs, time, height, width = original['output_shape']
    assert time == 3 and outputs % 128 == height % 2 == width % 2 == 0
    expected_cases = set(product(protocol['reduction_widths'], protocol['finite_calls'],
                                 protocol['inverse_tokens_per_vector_add'], protocol['charge_final_link']))
    replayed = 0
    verified = []
    for case in report['cases']:
        parameters = tuple(case[key] for key in ('reduction', 'calls', 'inverse', 'final'))
        expected_cases.remove(parameters)
        assert case['sites_per_call'] == outputs // 128 * (height // 2) * (width // 2)
        static, mixed = case['static'], case['mixed']
        assert static[-1] == 0 and mixed[-3:-1] == [6, 6]
        assert 0 < mixed[-1] < protocol['mix_denominator']
        samples = {key: check(case[key], case, protocol, original) for key in ('static', 'mixed')}
        replayed += sum(map(len, samples.values()))
        # Enumerate independently one full phase period and both boundaries.
        for first, last, numerator in [*product(range(8), range(8), (0,)),
                                        *product((6,), (6,), range(1, protocol['mix_denominator']))]:
            incumbent = mixed if numerator else static
            for cohort in protocol['cohort_sizes']:
                batch_count = case['sites_per_call'] * case['calls'] // cohort
                limit = min(batch_count, 4 + (4 if numerator else 1))
                subset_total = limit * cohort
                compact_case = dict(case, sites_per_call=subset_total, calls=1)
                candidate = [0, 0, 0, cohort, first, last, numerator]
                events = replay(candidate, compact_case, protocol, original)
                arg = max(row[3] for row in events)
                result = max(row[4] for row in events)
                if arg > protocol['argument_buffer_bytes'] or result > protocol['result_buffer_bytes']:
                    continue
                if batch_count > limit:
                    period = limit - 4
                    assert period > 0 and (batch_count - limit) % period == 0
                    repeats = (batch_count - limit) // period
                else:
                    repeats = 0
                cost = sum(max(event[:3]) for event in events)
                cost += repeats * sum(max(event[:3]) for event in events[4:limit])
                assert incumbent <= [cost, arg, result, cohort, first, last, numerator]
        verified.append(dict(parameters=parameters,
                             static_trace_sha256=sha256(json.dumps(samples['static']).encode()).hexdigest(),
                             mixed_trace_sha256=sha256(json.dumps(samples['mixed']).encode()).hexdigest()))
    assert not expected_cases
    control = report['cases'][0]
    for index in range(3):
        changed = control['static'].copy()
        changed[index] += 1
        try:
            check(changed, control, protocol, original)
        except AssertionError:
            continue
        raise AssertionError('Modified service or occupancy was accepted')
    audit = dict(cases=len(verified), replayed_epochs=replayed, corruptions_rejected=3, rows=verified)
    (args.directory / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(f'Verified {len(verified)} cases and {replayed} explicit epochs', flush=True)


if __name__ == '__main__':
    main()
