"""Price finite weight-cache traces for previously verified tile schedules."""

import argparse
from collections import Counter, OrderedDict
from hashlib import sha256
from itertools import product
import io
import json
from math import prod
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'data/conv-weight-contexts-20261216/protocol.json'
SELECT = ('e0', 'e1', 'e2')
TRANSFORM = ('e0', 'sum', 'signed', 'e2')


def tasks(extents, mask, panel, layout):
    transformed = {axis for axis in range(3) if (mask >> axis) & 1}
    coordinates = [TRANSFORM if axis in transformed else (None,) for axis in range(3)]
    taps = [(None,) if axis in transformed else SELECT for axis in range(3)]
    stationary = prod((size + 1) // 2 if axis in transformed else size for axis, size in enumerate(extents))
    def key(plane, tap):
        coefficients = tuple(p if p is not None else t for p, t in zip(plane, tap, strict=True))
        return (panel, coefficients) if layout == 'canonical' else (panel, mask, coefficients)
    contractions = [tuple(key(plane, tap) for tap in product(*taps)) for plane in product(*coordinates)]
    return contractions * stationary, stationary * (0, 4, 24, 112)[len(transformed)]


def prepare(mode, cohort, layout, order, sites, panels):
    pair, tail, numerator = mode
    recipes = {}
    for panel in range(panels):
        recipes[panel, 'base'] = tasks((2, 2, 2), pair, panel, layout)
        recipes[panel, 'full'] = tasks((2, 2, 2), 7, panel, layout)
        recipes[panel, 'tail'] = tasks((1, 2, 2), tail, panel, layout)
    batches = []
    for start in range(0, sites * panels, cohort):
        contractions = []
        adds = 0
        for index in range(start, start + cohort):
            transform = (index + 1) * numerator // 4 != index * numerator // 4
            panel = index // sites
            first, a = recipes[panel, 'full' if transform else 'base']
            last, b = recipes[panel, 'tail']
            contractions.extend(first)
            contractions.extend(last)
            adds += a + b
        grouped = Counter(contractions) if order == 'grouped' else None
        if grouped is None:
            request_order = [context for contraction in contractions for context in contraction]
            scratch = int(any(len(item) > 1 for item in contractions))
        else:
            request_order = [context for contraction in grouped for context in contraction]
            scratch = max((count for item, count in grouped.items() if len(item) > 1), default=0)
        issues = sum(map(len, contractions))
        batches.append((issues, len(contractions), adds, 12 * cohort, scratch, request_order))
    return batches


def misses(batches, slots):
    cache = OrderedDict()
    result = []
    for *_, requests in batches:
        count = 0
        for context in requests:
            if context in cache:
                cache.move_to_end(context)
            else:
                count += 1
                cache[context] = None
                if len(cache) > slots:
                    cache.popitem(last=False)
        result.append(count)
    return result


def service(batches, fills, slots, calls, protocol):
    epochs = len(batches) * calls
    arg = res = empty = lower = upper = 0
    for at in range(epochs + 4):
        def stage(age):
            index = at - age
            return batches[index % len(batches)][:5] if 0 <= index < epochs else (0, 0, 0, 0, 0)
        i, m, r, v, f = (stage(age) for age in range(5))
        link = i[0] + 2 * r[1] + 2 * f[3]
        array = 2 * m[0]
        vector = v[2]
        weight = fills[(at - 1) % len(batches)] * protocol['context_link_tokens'] if 1 <= at <= epochs else 0
        arg = max(arg, slots * 32768 + 256 * (i[0] + m[0]))
        res = max(res, 512 * (m[1] + 2 * r[1] + v[1] + v[3] + f[3] + m[4]))
        empty += max(link, array, vector)
        lower += max(link + weight, array, vector)
        upper += max(link + weight, array + weight, vector)
    return dict(argument_bytes=arg, result_bytes=res, base_tokens=empty, lower_tokens=lower, upper_tokens=upper,
                fits=arg <= protocol['argument_bytes'] and res <= protocol['result_bytes'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    frozen = PROTOCOL.read_bytes()
    protocol = json.loads(frozen)
    parent = (ROOT / protocol['parent']).read_bytes()
    assert sha256(parent).hexdigest() == protocol['parent_sha256']
    with zipfile.ZipFile(io.BytesIO(parent)) as capsule:
        call = json.loads(capsule.read('projection.json'))['call']
    assert call['channels'] == protocol['channels'] == protocol['reduction'] == 128
    assert call['kernel'] == [3, 3, 3] and protocol['token_bytes'] == 256
    batch, outputs, time, height, width = call['output_shape']
    assert batch == 1 and time == 3 and outputs % 128 == height % 2 == width % 2 == 0
    sites, panels = (height // 2) * (width // 2), outputs // 128
    rows = []
    for name, cohort, layout, order in product(protocol['modes'], protocol['cohort_sizes'],
                                              protocol['layouts'], protocol['orders']):
        assert sites % cohort == 0
        batches = prepare(protocol['modes'][name], cohort, layout, order, sites, panels)
        keys = {key for batch_row in batches for key in batch_row[-1]}
        # Every reference in a later call has at least six intervening
        # disjoint panel sets since its previous call's same-panel uses.
        for slots, calls in product(protocol['cache_slots'], protocol['calls']):
            counts = {panel: sum(key[0] == panel for key in keys) for panel in range(panels)}
            assert (panels - 1) * min(counts.values()) >= slots
            loads = misses(batches, slots)
            rows.append(dict(mode=name, cohort=cohort, layout=layout, order=order, slots=slots, calls=calls,
                             distinct=len(keys), fills=sum(loads) * calls, max_epoch_fills=max(loads),
                             **service(batches, loads, slots, calls, protocol)))
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(protocol_sha256=sha256(frozen).hexdigest(), call=call, cases=rows)
    (args.output / 'projection.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f'Evaluated {len(rows)} weight-context traces', flush=True)


if __name__ == '__main__':
    main()
