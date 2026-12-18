"""Static spatial schedule at exactly 4,608 bytes, checked against a saved oracle."""

from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from audit_fixed_budget_interactions import blocks, dot, squared
from contrast_operand_lowering import quantize
from learned_column_observer_inputs import PROTOCOL, captured


def residual(row, widths):
    size = len(row) // len(widths)
    delta = []
    for i, bits in enumerate(widths):
        part = row[i * size:(i + 1) * size]
        delta.extend(a - b for a, b in zip(quantize(part, bits), part, strict=True))
    return delta


def main(output):
    payload = Path(__file__).with_name('slot.zip').read_bytes()
    assert sha256(payload).hexdigest() == 'd4b19d4963504b0bce26dfe4cb238bc2e5f9a96a29a51ee57f08cf338b1d2ca7'
    with ZipFile(io.BytesIO(payload)) as archive:
        prior = json.loads(archive.read('report.json'))
    raw, inputs, _, _, meta = captured(dict(json.loads(PROTOCOL.read_bytes()), contiguous_rows=1024))
    assert meta['common_exponent'] == prior['exponent']
    bank = [sum((quantize(p, 8) for p in blocks(w)), ()) for w in raw]
    result = {}
    for rotation in range(6):
        losses = []
        for i, row in enumerate(inputs):
            widths = [6] * 6
            if i % 8 in (0, 3, 6):
                widths[(rotation + i % 8 // 3 * 2) % 6] = 5
            delta = residual(row, widths)
            losses.append(squared([dot(w, delta) for w in bank]))
        assert 6 * 8 + (6 * 8 * 6 - 3) * 128 // 8 == 4608
        result[rotation] = losses
        for group, packets in enumerate(prior['groups']):
            part = losses[512*group:512*(group+1)]
            totals = [sum(part[i:i+8]) for i in range(0, 512, 8)]
            baseline = sum(sum(p['errors']['uniform']) for p in packets)
            best = [sum(p['errors']['oracle-defer']) for p in packets]
            print('GRID', group, rotation, sum(part)/baseline, sum(part)/sum(best),
                  sum(x < y for x, y in zip(totals, best, strict=True)), flush=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(result))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
