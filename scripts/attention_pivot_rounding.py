"""Use bounded unresolved codes to preserve a value pivot during P rounding."""

import argparse
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import combinations, product
import json
from math import isqrt
from pathlib import Path

from attention_value_certificate import PROTOCOL as CAPTURE, ROOT, codes, heads, interval, plans


PROTOCOL = ROOT / "data/attention-pivot-rounding-20261216/protocol.json"


def half_up(value):
    return (2 * value.numerator + value.denominator) // (2 * value.denominator)


def prefix_round(inputs, tags):
    sums = {}
    sent = {}
    result = []
    for x, tag in zip(inputs, tags, strict=True):
        sums[tag] = sums.get(tag, Fraction(0)) + x
        goal = half_up(sums[tag])
        result.append(goal - sent.get(tag, 0))
        sent[tag] = goal
    return result


def reduce_pending(pending, pivot, output):
    indices = list(pending)
    if len(indices) == 2:
        directions = (1, -1)
    else:
        a, b, c = (pivot[i] for i in indices)
        directions = (b - c, c - a, a - b)
    assert any(directions)
    advance = min((1 - pending[i]) / d if d > 0 else pending[i] / -d
                  for i, d in zip(indices, directions, strict=True) if d)
    for i, d in zip(indices, directions, strict=True):
        x = pending[i] + advance * d
        if x == 0 or x == 1:
            output[i] += int(x)
            del pending[i]
        else:
            pending[i] = x
    assert len(pending) < len(indices)


def pivot_round(inputs, pivot):
    output = [x.numerator // x.denominator for x in inputs]
    pending = {}
    for i, (x, base) in enumerate(zip(inputs, output, strict=True)):
        if x != base:
            pending[i] = x - base
        if len(pending) == 3:
            reduce_pending(pending, pivot, output)
        if len(pending) == 2:
            i, j = pending
            if pivot[i] == pivot[j]:
                reduce_pending(pending, pivot, output)
    wanted = half_up(sum(pending.values()))
    center_twice = min(pivot) + max(pivot)
    directions = {i: 2 * pivot[i] - center_twice for i in pending}
    fixed = sum(pending[i] * w for i, w in directions.items())
    rounded = min(combinations(pending, wanted), key=lambda subset: (abs(sum(directions[i] for i in subset) - fixed),
                                                                       subset))
    for i in rounded:
        output[i] += 1
    remainder = sum((int(i in rounded) - value) * pivot[i] for i, value in pending.items())
    return output, remainder


def ceil_sqrt(value):
    root = isqrt(value)
    return root + (root*root != value)


def geometry(v, width):
    tiles, _, _, tags = plans(v, width)
    tag_sets = iter(tags)
    result = []
    for rows, synopsis in tiles:
        if len(rows) == 1:
            column, low = 0, rows
        else:
            column, low = next(tag_sets)
        group = set(low)
        values = [v[i] for i in rows]
        pivot = [row[column] for row in values]
        n = len(rows)
        s = sum(pivot)
        sw = synopsis[column][3]
        coefficients = [(mass, n * sum(a*b for a, b in zip(pivot, col, strict=True)) - s*mass, spread)
                        for (_, _, mass, spread), col in zip(synopsis, zip(*values, strict=True), strict=True)]
        result.append((rows, column, [i in group for i in rows], pivot, s, sw, coefficients))
    assert next(tag_sets, None) is None
    return tiles, result


def projected_interval(e, records, pivot_errors, baseline):
    lower = [0] * len(baseline[0])
    upper = [0] * len(lower)
    for record, pivot_error in zip(records, pivot_errors, strict=True):
        positions, _, _, _, s, sw, entries = record
        local = [e[i] for i in positions]
        n = len(local)
        mass = sum(local)
        energy = n * sum(x*x for x in local) - mass*mass
        for j, (total, cross, spread) in enumerate(entries):
            if sw:
                den = n * sw
                middle = mass * total * sw + cross * (n * pivot_error - mass * s)
                radius = ceil_sqrt(energy * (spread * sw - cross*cross) * sw)
            else:
                den = n
                middle = mass * total
                radius = ceil_sqrt(energy * spread)
            lower[j] += (middle - radius) // den
            upper[j] += -(-(middle + radius) // den)
    return [[max(a, b) for a, b in zip(lower, baseline[0], strict=True)],
            [min(a, b) for a, b in zip(upper, baseline[1], strict=True)]]


def candidate(row, v, method, width, bits, tiles, records):
    e = codes(row, bits, width) if method == "nearest" else []
    pivot_errors = []
    cap = (1 << bits) - 1
    for positions, _, labels, pivot, *_ in records:
        values = [row[i] for i in positions]
        needed = (max(values) + cap - 1) // cap
        step = 1 << (max(1, needed) - 1).bit_length()
        if method == "nearest":
            error = [e[i] for i in positions]
        else:
            scaled = [Fraction(x, step) for x in values]
            if method == "pivot_round":
                output, expected = pivot_round(scaled, pivot)
            else:
                tags = labels if method == "tag_prefix" else [0] * len(values)
                output = prefix_round(scaled, tags)
            assert all(0 <= q <= cap for q in output)
            error = [step * q - x for q, x in zip(output, values, strict=True)]
            e.extend(error)
        transfer = sum(q*w for q, w in zip(error, pivot, strict=True))
        if method == "pivot_round":
            assert transfer == expected * step
        pivot_errors.append(transfer)
    exact = [sum(x*a for x, a in zip(e, col, strict=True)) for col in zip(*v, strict=True)]
    base = interval(e, tiles, True)
    projection = projected_interval(e, records, pivot_errors, base)
    return dict(worst=[max(map(abs, exact)), max(abs(x) for sides in base for x in sides),
                       max(abs(x) for sides in projection for x in sides)],
                coordinate_sha256=sha256(json.dumps([exact, base, projection]).encode()).hexdigest(),
                pivot_errors=pivot_errors, residual_sha256=sha256(json.dumps(e).encode()).hexdigest())


def cases(spec, capture):
    for key, p, v, _, _ in heads(capture):
        by_width = {width: geometry(v, width) for width in capture["key_tiles"]}
        for width, bits, method in product(capture["key_tiles"], capture["probability_bits"], spec["methods"]):
            yield key, p, v, width, bits, method, by_width[width]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    spec = json.loads(PROTOCOL.read_bytes())
    capture = json.loads(CAPTURE.read_bytes())
    sampled = []
    for key, p, v, width, bits, method, (tiles, records) in cases(spec, capture):
        sampled.append(dict(head=key, width=width, bits=bits, method=method,
                            rows=[candidate(row, v, method, width, bits, tiles, records) for row in p]))
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps({"cases": sampled}, separators=(",", ":")).encode(), mtime=0))
    print(json.dumps({"head_settings": len(sampled), "rows": sum(len(row["rows"]) for row in sampled)}))


if __name__ == "__main__":
    main()
