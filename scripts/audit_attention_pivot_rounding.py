"""Reconstruct pivot rounding using boundary solves and verify PV certificates."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import product
import json
from math import ceil, floor, isqrt
from pathlib import Path

from attention_pivot_rounding import CAPTURE, PROTOCOL
from attention_value_certificate import heads
from audit_attention_value_certificate import enclosure, partition, residual


def bound_vertex(entries, w):
    a, b, c = entries
    mass = a[1] + b[1] + c[1]
    moment = sum(w[i] * x for i, x in entries)
    alternatives = []
    for (i, _), (j, _), (k, _) in ((a, b, c), (b, c, a), (c, a, b)):
        if w[j] == w[k]:
            continue
        edge = int(w[j] > w[k])
        available = mass - edge
        y = (moment - edge * w[i] - available * w[k]) / (w[j] - w[k])
        z = available - y
        if 0 <= y <= 1 and 0 <= z <= 1:
            alternatives.append({i: Fraction(edge), j: y, k: z})
    assert alternatives and all(x == alternatives[0] for x in alternatives)
    return alternatives[0]


def recover_pivot(p, w, step):
    q, remainder = zip(*(divmod(x, step) for x in p), strict=True)
    codes = list(q)
    live = []
    for i, carry in enumerate(remainder):
        if carry:
            live.append((i, Fraction(carry, step)))
        if len(live) == 3:
            vertex = bound_vertex(live, w)
            for j, value in vertex.items():
                if value == 1:
                    codes[j] += 1
            live = [(j, vertex[j]) for j, _ in live if 0 < vertex[j] < 1]
        if len(live) == 2 and w[live[0][0]] == w[live[1][0]]:
            (a, x), (b, y) = live
            pair = x + y
            if pair >= 1:
                codes[a] += 1
                live = [(b, pair - 1)] if pair > 1 else []
            else:
                live = [(a, pair)]
        if len(live) == 2:
            (a, x), (b, y) = live
            assert step * (x+y) == int(step * (x+y))
            assert step * (w[a]*x + w[b]*y) == int(step * (w[a]*x + w[b]*y))
            for f in (x, y):
                assert step * abs(w[a] - w[b]) % f.denominator == 0
    mass = sum(x for _, x in live)
    up = floor(mass + Fraction(1, 2))
    center = Fraction(min(w) + max(w), 2)
    current = sum(x * (w[i] - center) for i, x in live)
    choices = []
    for mask in range(1 << len(live)):
        if mask.bit_count() == up:
            selected = tuple(i for j, (i, _) in enumerate(live) if mask & (1 << j))
            distance = abs(sum(w[i] - center for i in selected) - current)
            choices.append((distance, selected))
    for i in min(choices)[1]:
        codes[i] += 1
    return codes


def prepare(p, segments, bits, method):
    cap = 2 ** bits - 1
    output = []
    for indices, w, tags, _ in segments:
        values = [p[i] for i in indices]
        step = 1
        while cap * step < max(values):
            step *= 2
        if method == "nearest":
            error = residual(values, len(values), bits)
            code = [(x + e) // step for x, e in zip(values, error, strict=True)]
        elif method == "pivot_round":
            code = recover_pivot(values, w, step)
        else:
            sums = defaultdict(int)
            code = []
            labels = tags if method == "tag_prefix" else [False] * len(w)
            for x, tag in zip(values, labels, strict=True):
                before = sums[tag]
                sums[tag] += x
                q = floor(Fraction(sums[tag], step) + Fraction(1, 2)) - floor(Fraction(before, step) + Fraction(1, 2))
                code.append(q)
        assert all(0 <= q <= cap and q in (x // step, -(-x // step)) for x, q in zip(values, code, strict=True))
        local = [q * step - x for x, q in zip(values, code, strict=True)]
        if method in ("prefix", "pivot_round"):
            assert abs(sum(local)) * 2 <= step
        if method == "tag_prefix":
            assert all(abs(sum(x for x, flag in zip(local, tags, strict=True) if flag == side)) * 2 <= step
                       for side in (False, True))
        if method == "pivot_round":
            center = Fraction(min(w) + max(w), 2)
            assert abs(sum(x * (y - center) for x, y in zip(local, w, strict=True))) * 4 <= 3 * step * (max(w) - min(w))
        output.extend(local)
    return output


def metadata(v, width):
    tiles, _, _, tags = partition(v, width)
    iterator = iter(tags)
    result = []
    for indices, moments in tiles:
        pivot, subset = (0, indices) if len(indices) == 1 else next(iterator)
        tag = set(subset)
        w = [v[i][pivot] for i in indices]
        mean = Fraction(sum(w), len(w))
        cross = [sum(wi * v[i][j] for i, wi in zip(indices, w, strict=True)) - mean * moments[j][2]
                 for j in range(len(v[0]))]
        result.append((indices, w, [i in tag for i in indices], (mean, moments[pivot][3], cross, moments)))
    assert next(iterator, None) is None
    return tiles, result


def affine_box(e, segments, prior):
    lo, hi = [0] * len(prior[0]), [0] * len(prior[0])
    observed = []
    for indices, w, _, (mean, scaled_variance, cross, moments) in segments:
        err = [e[i] for i in indices]
        n = len(err)
        mass = sum(err)
        transfer = sum(q * a for q, a in zip(err, w, strict=True))
        observed.append(transfer)
        centered = sum(q*q for q in err) - Fraction(mass*mass, n)
        variance = Fraction(scaled_variance, n)
        for j, (_, _, values, spread) in enumerate(moments):
            if variance:
                coefficient = cross[j] / variance
                center = Fraction(mass * values, n) + coefficient * (transfer - mass * mean)
                spread = Fraction(spread, n) - coefficient * cross[j]
                scale = n * scaled_variance
            else:
                center = Fraction(mass * values, n)
                spread = Fraction(spread, n)
                scale = n
            square = centered * spread * scale**2
            assert square.denominator == 1 and square >= 0
            margin = Fraction(1 + isqrt(square.numerator - 1) if square else 0, scale)
            lo[j] += floor(center - margin)
            hi[j] += ceil(center + margin)
    return [[max(a, b) for a, b in zip(lo, prior[0], strict=True)],
            [min(a, b) for a, b in zip(hi, prior[1], strict=True)]], observed


def measure(record, rows, v, tiles, segments, counts, spec):
    method, width, bits = (record[k] for k in ("method", "width", "bits"))
    columns = list(zip(*v, strict=True))
    maximum = max(max(map(abs, col)) for col in columns)
    amplitude = []
    for q, stored in zip(rows, record["rows"], strict=True):
        e = prepare(q, segments, bits, method)
        assert stored["residual_sha256"] == sha256(json.dumps(e).encode()).hexdigest()
        exact = [sum(a*b for a, b in zip(e, col, strict=True)) for col in columns]
        moments = enclosure(e, tiles, True)
        projected, observed = affine_box(e, segments, moments)
        assert stored["pivot_errors"] == observed
        assert stored["coordinate_sha256"] == sha256(json.dumps([exact, moments, projected]).encode()).hexdigest()
        assert all(a <= y <= b for a, y, b in zip(projected[0], exact, projected[1], strict=True))
        errors = [max(map(abs, exact)), max(abs(x) for sides in moments for x in sides),
                  max(abs(x) for sides in projected for x in sides)]
        assert errors == stored["worst"]
        counts["validated_output_coordinates"] += len(exact)
        amplitude.append(errors[0])
        for k in spec["tolerance_denominators"]:
            key = f"{width}/{bits}/{method}/{k}"
            for name, value in zip(("realized", "moments", "projection"), errors, strict=True):
                counts[key + "/" + name] += value * k <= sum(q) * maximum
    return amplitude


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    spec, capture = (json.loads(path.read_bytes()) for path in (PROTOCOL, CAPTURE))
    stored = iter(json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))["cases"])
    counts = Counter()
    for key, p, v, _, _ in heads(capture):
        descriptions = {width: metadata(v, width) for width in capture["key_tiles"]}
        for width, bits in product(capture["key_tiles"], capture["probability_bits"]):
            errors = {}
            for method in spec["methods"]:
                row = next(stored)
                assert (row["head"], row["width"], row["bits"], row["method"]) == (key, width, bits, method)
                errors[method] = measure(row, p, v, *descriptions[width], counts, spec)
            for a, b in (("pivot_round", "nearest"), ("pivot_round", "prefix"), ("tag_prefix", "prefix")):
                for x, y in zip(errors[a], errors[b], strict=True):
                    outcome = "smaller" if x < y else "larger" if x > y else "equal"
                    counts[f"{width}/{bits}/{a}_vs_{b}/{outcome}"] += 1
    assert next(stored, None) is None
    report = dict(counts=counts)
    (target / "audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
