"""Price a finite activation packet and allocate widths from current ranges."""

from itertools import product
import json
from pathlib import Path
import sys

from audit_fixed_budget_interactions import blocks, dot, squared, MODES
from contrast_operand_lowering import cover, quantize
from learned_column_observer_inputs import PROTOCOL, captured


SHORT = tuple(m for m in product(range(4, 9), repeat=3) if sum(m) == 17)
MENU = MODES + SHORT
GROUP = 8
SHORT_ROWS = 3


def packet_bytes(short, mode_bits, line, scales=3):
    header = GROUP * scales + (GROUP * mode_bits + 7) // 8
    raw = 32 * (18 * GROUP - short) + header
    return (raw + line - 1) // line * line


def evaluate(row, kernels, energy):
    steps, local, outputs = {}, {}, {}
    for i, block in enumerate(blocks(row)):
        for width in range(4, 9):
            key = i, width
            steps[key] = 1 << (2 * cover(block, width))
            delta = [a - b for a, b in zip(quantize(block, width), block, strict=True)]
            local[key] = squared(delta)
            outputs[key] = [dot(w, delta) for w in kernels[i]]
    scores = {k: [] for k in ('range', 'weighted', 'source', 'oracle')}
    for mode in MENU:
        keys = list(enumerate(mode))
        scores['range'].append(sum(steps[k] for k in keys))
        scores['weighted'].append(sum(steps[k] * energy[k[0]] for k in keys))
        scores['source'].append(sum(local[k] for k in keys))
        scores['oracle'].append(squared([sum(v) for v in zip(*(outputs[k] for k in keys), strict=True)]))
    return scores


def allocate(packet, score, short, adaptive):
    choices = []
    for row in packet:
        values = row[score]
        long_id = min(range(len(MODES)), key=values.__getitem__)
        short_id = min(range(len(MODES), len(MENU)), key=values.__getitem__)
        choices.append((values[short_id] - values[long_id], short_id, long_id))
    order = range(len(packet))
    if adaptive:
        order = sorted(order, key=lambda i: choices[i][0])
    selected = set(order[:short])
    return [entry[1] if i in selected else entry[2] for i, entry in enumerate(choices)]


def main(output):
    spec = json.loads(PROTOCOL.read_bytes())
    # Materialize only the requested 64 packets.
    raw, inputs, _, _, meta = captured(dict(spec, contiguous_rows=512))
    assert meta['selected'] == list(range(512))
    weights = [sum((quantize(p, 8) for p in blocks(w)), ()) for w in raw]
    kernels = list(zip(*(blocks(w) for w in weights), strict=True))
    energy = [sum(map(squared, panel)) for panel in kernels]
    assert len(MENU) <= 32 and len(set(MENU)) == len(MENU)
    records = [evaluate(row, kernels, energy) for row in inputs]
    packets = [records[i:i + GROUP] for i in range(0, len(records), GROUP)]
    baseline = [r['oracle'][0] for r in records]
    summary = {}
    for score in records[0]:
        for short, adaptive in ((0, False), (SHORT_ROWS, False), (SHORT_ROWS, True)):
            ids = []
            for packet in packets:
                selected = allocate(packet, score, short, adaptive)
                assert sum(sum(MENU[i]) for i in selected) == GROUP * 18 - short
                ids.extend(selected)
            error = [r['oracle'][i] for r, i in zip(records, ids, strict=True)]
            packet_changes = [sum(error[i:i+GROUP]) - sum(baseline[i:i+GROUP])
                              for i in range(0, len(error), GROUP)]
            key = f'{score}/{short}/{"sorted" if adaptive else "fixed"}'
            summary[key] = dict(sse=sum(error) / sum(baseline),
                                worse_packets=sum(v > 0 for v in packet_changes),
                                worse_rows=sum(x > y for x, y in zip(error, baseline, strict=True)),
                                worst=max(x / y for x, y in zip(error, baseline, strict=True) if y))
            print(key, summary[key], flush=True)
    layout = {line: [packet_bytes(0, 0, line), packet_bytes(3, 5, line)]
              for line in (32, 64, 128, 256)}
    print('layout', layout)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(dict(menu=MENU, scores=records, summary=summary, layout=layout,
                                      energy=energy, exponent=meta['common_exponent'], source=spec)))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
