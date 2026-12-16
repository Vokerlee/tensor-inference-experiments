"""Schedule tile cohorts for boundary-aware convolution with a shared link."""

import argparse
import gzip
from hashlib import sha256
from itertools import product
import json
from math import prod
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'data/conv-tile-overlap-20261216/protocol.json'


def descriptor(extents, mask, channels, panel, reduction):
    axes = tuple(axis for axis in range(3) if mask & (1 << axis))
    dim = len(axes)
    tiles = prod((size + 1) // 2 if axis in axes else size for axis, size in enumerate(extents))
    width = channels * 3 ** (3 - dim)
    returns = tiles * 4**dim
    inverse = tiles * sum(4 * 2**stage * 4 ** (dim - stage - 1) for stage in range(dim))
    assert panel == 128
    return returns * ((width + reduction - 1) // reduction), returns, inverse


def make_batch(modes, cohort, numerator, index, denominator):
    complete, full, tail = modes
    after = ((index + 1) * cohort * numerator) // denominator
    before = (index * cohort * numerator) // denominator
    transformed = after - before
    return tuple((cohort - transformed) * base + transformed * other + cohort * suffix
                 for base, other, suffix in zip(complete, full, tail, strict=True)) + (12 * cohort,)


def epoch(schedule, protocol, inverse, final, at):
    batches, cohort, modes, numerator = schedule
    def batch(age):
        if 0 <= at - age < batches:
            return make_batch(modes, cohort, numerator, at - age, protocol['mix_denominator'])
        return (0, 0, 0, 0)

    incoming, matrix, raw, vector, outgoing = (batch(age) for age in range(5))
    link = incoming[0] + 2 * raw[1] + final * 2 * outgoing[3]
    array = matrix[0] * protocol['array_tokens_per_issue']
    vector_alu = vector[2] * inverse
    arg = protocol['argument_reservation_bytes'] + 256 * (incoming[0] + matrix[0])
    result = 512 * (matrix[1] + 2 * raw[1] + vector[1] + vector[3] + outgoing[3])
    return [link, array, vector_alu, arg, result]


def consider(schedule, protocol, inverse, final):
    batches, cohort, _, numerator = schedule
    period = protocol['mix_denominator'] if numerator else 1
    warm = [epoch(schedule, protocol, inverse, final, index) for index in range(min(batches, 4))]
    drain = [epoch(schedule, protocol, inverse, final, index) for index in range(batches, batches + 4)]
    steady = max(0, batches - 4)
    middle = [epoch(schedule, protocol, inverse, final, 4 + index) for index in range(min(steady, period))]
    repetitions, remainder = divmod(steady, period)
    repeated = sum(max(row[:3]) for row in middle) * repetitions
    cost = sum(max(row[:3]) for row in warm + drain + middle[:remainder]) + repeated
    arg = max(row[3] for row in warm + middle + drain)
    result = max(row[4] for row in warm + middle + drain)
    if arg <= protocol['argument_buffer_bytes'] and result <= protocol['result_buffer_bytes']:
        return cost, arg, result, cohort
    return None


def evaluate(call, protocol):
    panel = protocol['output_panel_width']
    batch, outputs, time, height, width = call['output_shape']
    assert (batch, time) == (1, 3) and height % 2 == width % 2 == 0
    assert outputs % panel == 0 and call['kernel'] == [3, 3, 3]
    sites = (height // 2) * (width // 2) * (outputs // panel)
    for reduction in protocol['reduction_widths']:
        complete = [descriptor((2, 2, 2), mask, call['channels'], panel, reduction) for mask in range(8)]
        tail = [descriptor((1, 2, 2), mask, call['channels'], panel, reduction) for mask in range(8)]
        for calls, inverse, final in product(protocol['finite_calls'],
                                              protocol['inverse_tokens_per_vector_add'],
                                              protocol['charge_final_link']):
            candidates = []
            for first, last in product(range(8), repeat=2):
                candidates.append((first, last, 0))
            candidates += [(6, 6, i) for i in range(1, protocol['mix_denominator'])]
            best_static = None
            best_mixed = None
            for first, last, numerator in candidates:
                modes = (complete[first], complete[7], tail[last])
                for cohort in protocol['cohort_sizes']:
                    assert (sites * calls) % cohort == 0
                    schedule = (sites * calls // cohort, cohort, modes, numerator)
                    valid = consider(schedule, protocol, inverse, final)
                    if valid is not None:
                        candidate = (*valid, first, last, numerator)
                        if numerator:
                            best_mixed = candidate if best_mixed is None else min(best_mixed, candidate)
                        else:
                            best_static = candidate if best_static is None else min(best_static, candidate)
            assert best_static is not None and best_mixed is not None
            yield dict(reduction=reduction, calls=calls, inverse=inverse, final=final,
                       sites_per_call=sites, static=best_static, mixed=best_mixed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = PROTOCOL.read_bytes()
    protocol = json.loads(source)
    raw = (ROOT / protocol['profile']).read_bytes()
    assert sha256(raw).hexdigest() == protocol['profile_sha256']
    profile = json.loads(gzip.decompress(raw))
    call = profile['geometry']['convolution_calls'][protocol['call_index']]
    rows = list(evaluate(call, protocol))
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(source).hexdigest(), call=call, cases=rows)
    (args.output / 'projection.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Evaluated {len(rows)} finite tile overlap cases', flush=True)


if __name__ == '__main__':
    main()
