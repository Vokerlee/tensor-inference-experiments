"""Schedule panel-local weight reuse against explicit output lifetimes."""

import argparse
import io
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile

from conv_tile_overlap import descriptor

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'data/conv-panel-lifetime-20261216/protocol.json'


def contributions(mode, size, offset):
    first = 0 if mode == 'direct' else 6
    full = ((offset + size) // 4 - offset // 4) if mode == 'mix' else 0
    pair = descriptor((2, 2, 2), first, 128, 128, 128)
    transformed = descriptor((2, 2, 2), 7, 128, 128, 128)
    tail = descriptor((1, 2, 2), first, 128, 128, 128)
    return tuple((size - full) * a + full * b + size * c
                 for a, b, c in zip(pair, transformed, tail, strict=True)) + (12 * size,)


def epochs(mode, units, cohort):
    work = [contributions(mode, cohort, start) for start in range(0, units, cohort)]
    zero = (0, 0, 0, 0)
    work = [zero] * 4 + work + [zero] * 4
    for at in range(4, len(work)):
        incoming, matrix, raw, vector, outgoing = (work[at - age] for age in range(5))
        link = incoming[0] + 2 * raw[1] + 2 * outgoing[3]
        array = 2 * matrix[0]
        inverse = vector[2]
        argument = 256 * (incoming[0] + matrix[0])
        result = 512 * (matrix[1] + 2 * raw[1] + vector[1] + vector[3] + outgoing[3])
        yield link, array, inverse, argument, result, outgoing[3]


def schedule(protocol, case, panels, sites):
    mode, fmt, stripe, calls, cohort, consumer, preparation = case
    units = stripe * calls
    context = protocol['formats'][fmt]
    underlying = 27 if mode == 'direct' else 48
    generation = protocol['operations_per_mixed_panel'] if mode == 'mix' else 0
    weight = underlying * context
    resident = (underlying + (32 if mode == 'mix' else 0)) * context * protocol['token_bytes']
    stages = list(epochs(mode, units, cohort))
    pipeline_argument = max(row[3] for row in stages)
    order = [panel for group in range(sites // stripe)
             for panel in (range(panels) if group % 2 == 0 else range(panels - 1, -1, -1))]
    now = weight + generation
    first_ready = None
    argument_peak, result_peak, hidden = 0, 0, 0
    reloads, mode_prefetches = 1, 0
    for index, panel in enumerate(order):
        ordinal = index % panels
        changing = index + 1 < len(order) and order[index + 1] != panel
        prefetched = (changing and preparation == 'prefetch'
                      and 2 * resident + pipeline_argument <= protocol['argument_bytes'])
        remaining_weight = weight if changing else 0
        remaining_gen = generation if changing else 0
        saved_results = ordinal * units * 12 * 512 if consumer == 'resident_stripe' else 0
        argument_peak = max(argument_peak, resident * (1 + int(prefetched)) + pipeline_argument)
        mode_prefetches += int(prefetched)
        for link, array, inverse, _, result, outgoing in stages:
            if outgoing and ordinal == panels - 1 and consumer == 'backed_stripe':
                link += 2 * ordinal * outgoing
            duration = max(link, array, inverse)
            if prefetched:
                generates = min(duration - inverse, remaining_gen) if remaining_weight == 0 else 0
                transfer = min(duration - link, remaining_weight)
                remaining_gen -= generates
                remaining_weight -= transfer
                hidden += transfer + generates
            now += duration
            if consumer == 'resident_stripe' and ordinal < panels - 1:
                saved_results += outgoing * 512
            result_peak = max(result_peak, result + saved_results)
            if consumer == 'resident_stripe' and ordinal == panels - 1:
                saved_results -= ordinal * outgoing * 512
            if first_ready is None and outgoing and (consumer == 'panel_ready' or ordinal == panels - 1):
                first_ready = now
        now += remaining_weight + remaining_gen
        reloads += int(changing)
    return dict(elapsed=now, first_ready=first_ready, argument_peak=argument_peak, result_peak=result_peak,
                reloads=reloads, prefetches=mode_prefetches, hidden=hidden,
                fits=argument_peak <= protocol['argument_bytes'] and result_peak <= protocol['result_bytes'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    frozen = PROTOCOL.read_bytes()
    protocol = json.loads(frozen)
    raw = (ROOT / protocol['parent']).read_bytes()
    assert sha256(raw).hexdigest() == protocol['parent_sha256']
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        call = json.loads(archive.read('projection.json'))['call']
    batch, outputs, time, height, width = call['output_shape']
    assert call['channels'] == 128 and call['kernel'] == [3, 3, 3]
    assert batch == 1 and time == 3 and outputs % 128 == height % 2 == width % 2 == 0
    panels, sites = outputs // 128, height // 2 * (width // 2)
    args.output.mkdir(parents=True, exist_ok=False)
    names = ('mode', 'format', 'stripe', 'calls', 'cohort', 'consumer', 'preparation')
    cases = 0
    with (args.output / 'cases.jsonl').open('w', encoding='utf-8') as output:
        for row in product(('direct', 'spatial', 'mix'), protocol['formats'], protocol['stripe_sites'],
                           protocol['calls'], protocol['cohort_sizes'], protocol['consumers'], protocol['preparation']):
            if row[2] * row[3] % row[4]:
                continue
            cases += 1
            print(json.dumps({**dict(zip(names, row, strict=True)), **schedule(protocol, row, panels, sites)},
                             separators=(',', ':')), file=output)
    print(f'Evaluated {cases} panel lifetime schedules', flush=True)


if __name__ == '__main__':
    main()
