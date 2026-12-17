"""Check a reused attention pivot slot under shared and split low-bit scales."""

import argparse
from bisect import bisect_left
import gzip
from itertools import product
import json
from math import exp, frexp, fsum, ldexp, log, sqrt
from pathlib import Path

from attention_value_certificate import PROTOCOL, heads


WIDTH = 128
DIM = 64
AMPLITUDES = (0, 4, 16, 64)
BOOKS = {"INT4": tuple(range(-7, 8)),
         "E2M1": (-6, -4, -3, -2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2, 3, 4, 6)}


def walsh(index):
    return tuple((-1 if (index & j).bit_count() % 2 else 1) for j in range(DIM))


QUERIES = tuple(walsh(i) for i in range(4))
NULL = walsh(7)


def dot(left, right):
    return fsum(x * y for x, y in zip(left, right, strict=True))


def minus(left, right):
    return tuple(x - y for x, y in zip(left, right, strict=True))


def scores(keys):
    return [[dot(q, key) / 8 for key in keys] for q in QUERIES]


def maxabs(values):
    return max(map(abs, values))


def pivot_range(block, gauge):
    by_feature = list(zip(*block, strict=True))
    lows = list(map(min, by_feature))
    highs = list(map(max, by_feature))
    radii = [max(max(x - lo, hi - x, abs(x - g)) for x, lo, hi, g in
                 zip(key, lows, highs, gauge, strict=True)) for key in block]
    return min(range(len(block)), key=radii.__getitem__), radii


def pack(block, gauge, pivot):
    anchor = block[pivot]
    return [minus(key, anchor if i != pivot else gauge) for i, key in enumerate(block)]


def unpack(raw, pivot):
    correction = raw[pivot]
    return [x + correction if i != pivot else correction for i, x in enumerate(raw)]


def scale(peak, cap):
    if not peak:
        return 1.
    _, exponent = frexp(peak / cap)
    step = ldexp(1., exponent - 1)
    if cap * step < peak:
        step *= 2
    assert cap * step / 2 < peak <= cap * step
    return step


def encode_column(column, step, book):
    result = []
    for x in column:
        value = x / step
        i = bisect_left(book, value)
        assert i < len(book)
        lo = max(0, i - 1)
        code = min((lo, i), key=lambda k: (abs(value - book[k]), (k - len(book) // 2) % 2))
        result.append(step * book[code])
    return result


def bf16(x):
    _, exponent = frexp(x)
    step_exponent = max(exponent - 8, -133)
    return ldexp(round(ldexp(x, -step_exponent)), step_exponent)


def encode(columns, book, split):
    ordinary = [i for i in range(len(columns)) if i != split]
    peak = max((maxabs(columns[i]) for i in ordinary), default=0.)
    step = scale(peak, book[-1])
    extra_step = step if split is None else scale(maxabs(columns[split]), book[-1])
    encoded = [encode_column(col, extra_step if i == split else step, book)
               for i, col in enumerate(columns)]
    return encoded, step, extra_step


def rebase_exact(encoded, step, book):
    codes = [tuple(x / step for x in col) for col in encoded]
    zero = (0,) * len(codes[0])
    if book == BOOKS["INT4"]:
        pivot, peak = pivot_range(codes, zero)
        if peak[pivot] <= book[-1]:
            return pivot
        return None
    alphabet = set(book)
    return next((i for i, anchor in enumerate(codes)
                 if all(x - y in alphabet for col in codes for x, y in
                        zip(col, anchor, strict=True))), None)


def exact_carrier(prepared, book):
    accepted, attempted = 0, 0
    for slots, _, _ in prepared.values():
        encoded, step, _ = encode(slots["global"][0], book, None)
        pivot = rebase_exact(encoded, step, book)
        attempted += 1
        if pivot is None:
            continue
        rebased = pack(encoded, (0,) * DIM, pivot)
        assert all(x / step in book for col in rebased for x in col)
        assert all(unpack(raw, pivot) == original for raw, original in
                   zip(scores(rebased), scores(encoded), strict=True))
        accepted += 1
    return dict(accepted=accepted, attempted=attempted)


def receiver(logits, values):
    output = []
    for row in logits:
        largest = max(row)
        p = [exp(x - largest) for x in row]
        norm = fsum(p)
        output.append([dot(p, column) / norm for column in values])
    return output


def metrics(candidate, ref):
    return [sqrt(fsum((x - y)**2 for x, y in zip(row, target, strict=True)) /
                 fsum(y*y for y in target)) for row, target in zip(candidate, ref, strict=True)]


def controls():
    checks = 0
    for points in product(product(range(-1, 2), repeat=2), repeat=3):
        for gauge in ((0, 0), (1, -1)):
            optimum, radii = pivot_range(points, gauge)
            explicit = [max(maxabs(col) for col in pack(points, gauge, i)) for i in range(3)]
            assert radii == explicit and explicit[optimum] == min(explicit)
            checks += 1
    assert all(dot(q, NULL) == 0 for q in QUERIES)
    return checks


def check_slots(source, captured, values, probability_exponent):
    logits = [[log(max(ldexp(p, probability_exponent), 2.**-126)) for p in row] for row in captured]
    base = [tuple(dot(column, coordinate) / 8 for coordinate in zip(*QUERIES, strict=True))
            for column in zip(*logits, strict=True)]
    value_columns = list(zip(*values, strict=True))
    reference = receiver(logits, value_columns)
    native = [[dot(row, col) / fsum(row) for col in value_columns] for row in captured]
    assert max(metrics(reference, native)) < 1e-12
    shape = len(base)
    blocks = [min(WIDTH, shape - start) for start in range(0, shape, WIDTH)]
    results = []
    for amplitude in AMPLITUDES:
        keys = [tuple(x + (amplitude if i // WIDTH % 2 else -amplitude) * t
                      for x, t in zip(row, NULL, strict=True)) for i, row in enumerate(base)]
        gauge = tuple(fsum(col) / shape for col in zip(*keys, strict=True))
        target = scores([minus(k, gauge) for k in keys])
        assert max(metrics(receiver(target, value_columns), reference)) < 1e-12
        prepared = {}
        for start in range(0, shape, WIDTH):
            block = keys[start:start + WIDTH]
            best, radii = pivot_range(block, gauge)
            slots = {"global": ([minus(k, gauge) for k in block], None),
                     "first": (pack(block, gauge, 0), 0), "best": (pack(block, gauge, best), best)}
            for col, pivot in (slots["first"], slots["best"]):
                for actual, wanted in zip(scores(col), target, strict=True):
                    error = minus(unpack(actual, pivot), wanted[start:start + len(block)])
                    assert maxabs(error) < 1e-11
            prepared[start] = slots, radii[0], radii[best]
        record = dict(source=source, amplitude=amplitude, keys=shape, blocks=blocks,
                      pivots=[(first, best) for _, first, best in prepared.values()], modes={},
                      exact={name: exact_carrier(prepared, book) for name, book in BOOKS.items()})
        for name, book in BOOKS.items():
            for mode in ("global", "first", "best", "split", "split-bf16", "split-exact"):
                decoded, steps = [[] for _ in QUERIES], []
                for slots, _, _ in prepared.values():
                    separated = mode.startswith("split")
                    col, pivot = slots["best" if separated else mode]
                    enc, primary, extra = encode(col, book, pivot if separated else None)
                    if mode == "split-bf16":
                        enc[pivot] = [bf16(x) for x in col[pivot]]
                        extra = None
                    if mode == "split-exact":
                        enc[pivot] = col[pivot]
                        extra = None
                    steps.append((primary, extra))
                    for target_row, raw in zip(decoded, scores(enc), strict=True):
                        target_row.extend(raw if pivot is None else unpack(raw, pivot))
                observed = receiver(decoded, value_columns)
                record["modes"][f"{name}/{mode}"] = dict(error=metrics(observed, reference), steps=steps)
        results.append(record)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = dict(json.loads(PROTOCOL.read_bytes()), calls=[5, 11])
    checks = controls()
    records = []
    for source, p, v, ep, _ in heads(spec):
        records.extend(check_slots(source, p, v, ep))
        print(f"Head {source} complete", flush=True)
    assert len(records) == 32
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(controls=checks, records=records)
    args.output.write_bytes(gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))


if __name__ == "__main__":
    main()
