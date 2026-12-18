"""One deferred slot, priced against a finer-scale equal-line control."""

import json
from pathlib import Path
import sys

from audit_fixed_budget_interactions import blocks, dot, squared
from audit_packed_matrix_allocation import GROUP, MENU, MODES, allocate, evaluate, packet_bytes
from contrast_operand_lowering import quantize
from learned_column_observer_inputs import PROTOCOL, captured


def deferred(packet, score):
    pending = None
    ids = [None] * GROUP
    for i, row in enumerate(packet):
        values = row[score]
        wide = min(range(len(MODES)), key=values.__getitem__)
        narrow = min(range(len(MODES), len(MENU)), key=values.__getitem__)
        item = (values[narrow] - values[wide], i, wide, narrow)
        if pending is None:
            pending = item
        else:
            pending, emit = sorted((pending, item))
            ids[emit[1]] = emit[2]
    ids[pending[1]] = pending[3]
    assert ids == allocate(packet, score, 1, True)
    return ids


def finer_error(row, weights):
    delta = []
    for i in range(0, len(row), 128):
        part = row[i:i + 128]
        delta.extend(a - b for a, b in zip(quantize(part, 6), part, strict=True))
    return squared([dot(w, delta) for w in weights])


def main(target):
    raw, inputs, _, _, meta = captured(dict(json.loads(PROTOCOL.read_bytes()), contiguous_rows=1024))
    weights = [sum((quantize(p, 8) for p in blocks(w)), ()) for w in raw]
    kernels = list(zip(*(blocks(w) for w in weights), strict=True))
    energy = [sum(map(squared, panel)) for panel in kernels]
    assert [packet_bytes(0, 0, 64, n) for n in (3, 6)] == [4672, 4672]
    assert packet_bytes(1, 5, 64) == 4608
    groups = []
    for start in (0, 512):
        data = []
        for i in range(start, start + 512, GROUP):
            batch = inputs[i:i + GROUP]
            packet = [evaluate(row, kernels, energy) for row in batch]
            errors = {'uniform': [row['oracle'][0] for row in packet],
                      'finer': [finer_error(row, weights) for row in batch]}
            choices = {}
            for score in packet[0]:
                for kind, ids in [('defer', deferred(packet, score)),
                                  ('first', allocate(packet, score, 1, False))]:
                    key = f'{score}-{kind}'
                    choices[key] = ids
                    errors[key] = [row['oracle'][j] for row, j in zip(packet, ids, strict=True)]
            data.append(dict(errors=errors, choices=choices))
        groups.append(data)
        for key in data[0]['errors']:
            losses = [sum(p['errors'][key]) for p in data]
            base = [sum(p['errors']['uniform']) for p in data]
            print('GRID', start, key, sum(losses) / sum(base),
                  sum(x > y for x, y in zip(losses, base, strict=True)), flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(dict(groups=groups, exponent=meta['common_exponent'])))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
