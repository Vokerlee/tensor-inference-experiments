"""Controlled quotient tests for block-diagonal linear-attention packing."""

from bisect import bisect_left
from collections import Counter
from math import ceil, fsum, ldexp, log2
from random import Random
from struct import Struct


CHANNELS = 32
EPSILON = 1e-15
FLOAT = Struct("<f")
WORD = Struct("<I")


def f32(value):
    return FLOAT.unpack(FLOAT.pack(value))[0]


def bf16(value):
    word = WORD.unpack(FLOAT.pack(value))[0]
    rounded = (word + 0x7fff + ((word >> 16) & 1)) & 0xffff0000
    return FLOAT.unpack(WORD.pack(rounded))[0]


def e4m3_values():
    return tuple(
        ldexp(mantissa / 8, -6) if exp == 0 else ldexp(1 + mantissa / 8, exp - 7)
        for exp in range(16) for mantissa in range(8)
        if (exp, mantissa) != (15, 7)
    )


E4M3 = e4m3_values()


def fp8(values):
    peak = max(map(abs, values))
    scale = ldexp(1.0, ceil(log2(peak / E4M3[-1]))) if peak else 1.0
    output = []
    for value in values:
        mag = abs(value) / scale
        upper = bisect_left(E4M3, mag)
        if upper == 0:
            level = 0
        else:
            assert upper < len(E4M3)
            lower = upper - 1
            near = mag - E4M3[lower]
            far = E4M3[upper] - mag
            level = lower if near < far or (near == far and lower % 2 == 0) else upper
        output.append(E4M3[level] * scale * (-1 if value < 0 else 1))
    return output


def dot(left, right):
    return fsum(x * y for x, y in zip(left, right, strict=True))


def fdot(left, right):
    total = 0.0
    for x, y in zip(left, right, strict=True):
        total = f32(x * y + total)
    return total


def score_fixture(kind, seed, return_operands=False):
    rng = Random(seed)
    tokens = 48
    columns = []
    for feature in range(CHANNELS):
        if kind == "small_denominator":
            power = -36 if feature % 3 == 0 else -8
        else:
            power = -5
        col = [ldexp(rng.randrange(1 if kind == "smooth" else 0, 25), power)
               for _ in range(tokens)]
        columns.append(col)
    values = []
    for j in range(CHANNELS):
        if kind == "balanced":
            values.append([rng.randrange(-5, 6) / 8 for _ in range(tokens)])
        elif kind == "outlier":
            values.append([rng.randrange(-3, 5) / 32 if i != j % tokens else (8 if j == 0 else -3)
                           for i in range(tokens)])
        else:
            values.append([(j + 8 + rng.randrange(-8, 9)) / 32 for _ in range(tokens)])
    b = [fsum(col) for col in columns]
    a = [[dot(col, value) for col in columns] for value in values]
    radius = max(abs(value) for col in values for value in col)
    assert all(abs(a[j][i]) <= radius * b[i] for j in range(CHANNELS) for i in range(CHANNELS))

    queries = []
    for i in range(24):
        row = [rng.randrange(0, 64) / 32 for _ in range(CHANNELS)]
        if kind == "small_denominator" and i % 2 == 0:
            row = [value if j % 3 == 0 else 0.0 for j, value in enumerate(row)]
        elif kind == "outlier" and i % 2 == 0:
            row = [value if j == i else 0.0 for j, value in enumerate(row)]
        queries.append(row)
    if return_operands:
        return a, b, radius, queries, columns, values
    return a, b, radius, queries


def score_observer(a, b, qa, qb, block):
    records = []
    for first in range(0, CHANNELS, block):
        last = first + block
        magnitude = max(abs(v) for col in a for v in col[first:last])
        error_a = max(abs(x - y) for col, code in zip(a, qa, strict=True)
                      for x, y in zip(col[first:last], code[first:last], strict=True))
        error_b = max(abs(x - y) for x, y in zip(b[first:last], qb[first:last], strict=True))
        positive = tuple(i for i in range(first, last) if qb[i] > 0)
        minimum = min((qb[i] for i in positive), default=0.0)
        records.append((first, last, magnitude, error_a, max(b[first:last]), error_b, positive, minimum))
    return records


def error_bound(records, q, qq, radius, denominator, separate):
    delta_n = delta_d = 0.0
    lower = EPSILON
    for first, last, magnitude, error_a, peak_b, error_b, positive, minimum in records:
        delta_q = fsum(abs(x - y) for x, y in zip(q[first:last], qq[first:last], strict=True))
        mass = fsum(qq[first:last])
        delta_n += delta_q * magnitude + mass * error_a
        delta_d += delta_q * peak_b + mass * error_b
        lower += minimum * fsum(qq[i] for i in positive)
    if separate:
        return delta_n / denominator
    return (delta_n + radius * delta_d) / lower


def centered_observer(a, b, qa, qb, block):
    pivot = max(range(CHANNELS), key=b.__getitem__)
    center = [col[pivot] / b[pivot] if b[pivot] else 0.0 for col in a]
    left = [[x - c * d for x, d in zip(col, b, strict=True)] for col, c in zip(a, center, strict=True)]
    right = [[x - c * d for x, d in zip(col, qb, strict=True)] for col, c in zip(qa, center, strict=True)]
    minimum = []
    for first in range(0, CHANNELS, block):
        ids = tuple(i for i in range(first, first + block) if b[i] > 0)
        minimum.append((ids, min((b[i] for i in ids), default=0.0)))
    return score_observer(left, b, right, qb, block), minimum, max(map(abs, center))


def centered_bound(observer, q, qq):
    records, minimum, pivot = observer
    delta_n = delta_d = 0.0
    lower_q = lower_qq = EPSILON
    centered_n = EPSILON * pivot
    for record, (raw_positive, raw_min) in zip(records, minimum, strict=True):
        first, last, magnitude, error_a, peak_b, error_b, positive, quant_min = record
        delta_q = fsum(abs(x - y) for x, y in zip(q[first:last], qq[first:last], strict=True))
        mass = fsum(qq[first:last])
        delta_n += delta_q * magnitude + mass * error_a
        delta_d += delta_q * peak_b + mass * error_b
        centered_n += magnitude * fsum(q[first:last])
        lower_q += raw_min * fsum(q[i] for i in raw_positive)
        lower_qq += quant_min * fsum(qq[i] for i in positive)
    return (delta_n + centered_n * delta_d / lower_q) / lower_qq


def quantify():
    summary = {}
    for kind in ("smooth", "balanced", "outlier", "small_denominator"):
        counts = Counter()
        for seed in range(4):
            a, b, radius, queries = score_fixture(kind, seed)
            for name in ("bf16", "fp8"):
                flat = [value for col in (*a, b) for value in col]
                encoded = list(map(bf16, flat)) if name == "bf16" else fp8(flat)
                *qa, qb = [encoded[i:i + CHANNELS] for i in range(0, len(encoded), CHANNELS)]
                observers = {size: score_observer(a, b, qa, qb, size) for size in (CHANNELS, 8)}
                centered = centered_observer(a, b, qa, qb, 8)
                for q in queries:
                    qq = list(map(bf16, q)) if name == "bf16" else fp8(q)
                    each = {}
                    reference = [dot(q, col) / (dot(q, b) + EPSILON) for col in a]
                    finite_ref = [f32(fdot(q, col) / f32(fdot(q, b) + EPSILON)) for col in a]
                    for separate in (False, True):
                        d = dot(q, b) + EPSILON if separate else dot(qq, qb) + EPSILON
                        real = [dot(qq, col) / d for col in qa]
                        error = max(abs(x - y) for x, y in zip(reference, real, strict=True))
                        bound = error_bound(observers[CHANNELS], q, qq, radius, d, separate)
                        block_bound = error_bound(observers[8], q, qq, radius, d, separate)
                        assert block_bound <= bound + radius * 2e-15
                        assert error <= block_bound + radius * 2e-15
                        joint_bound = block_bound if separate else min(block_bound, centered_bound(centered, q, qq))
                        assert error <= joint_bound + radius * 2e-15
                        finite_d = f32((fdot(q, b) if separate else fdot(qq, qb)) + EPSILON)
                        finite = [f32(fdot(qq, col) / finite_d) for col in qa]
                        finite_error = max(abs(x - y) for x, y in zip(finite_ref, finite, strict=True))
                        label = f"{name}/" + ("split_denom" if separate else "joint_denom")
                        counts[label + "/queries"] += 1
                        counts[label + "/actual"] += error <= radius / 128
                        counts[label + "/certified"] += bound <= radius / 128
                        counts[label + "/certified_block8"] += block_bound <= radius / 128
                        counts[label + "/certified_centered"] += joint_bound <= radius / 128
                        counts[label + "/finite"] += finite_error <= radius / 128
                        counts[label + "/certified_finite_violation"] += (
                            joint_bound <= radius / 128 and finite_error > radius / 128
                        )
                        each[separate] = error <= radius / 128
                    counts[name + "/only_joint"] += each[False] and not each[True]
                    counts[name + "/only_split"] += each[True] and not each[False]
        summary[kind] = counts
    return summary


def verify_packing(layouts, heads):
    """Check all physically declared zero rows and columns against individual heads."""
    rng = Random(107)
    packed_q = [[rng.randrange(0, 10) for _ in range(CHANNELS)] for _ in range(heads)]
    scores = [[[rng.randrange(-8, 11) for _ in range(CHANNELS)] for _ in range(CHANNELS + 1)]
              for _ in range(heads)]
    expected = {(h, j): dot(packed_q[h], col) for h, cols in enumerate(scores) for j, col in enumerate(cols)}
    for _, groups, physical_k, separate in layouts:
        actual = {}
        for columns in groups:
            present = sorted({h for h, _ in columns})
            index = {head: i * CHANNELS for i, head in enumerate(present)}
            lhs = [0] * physical_k
            for head, begin in index.items():
                lhs[begin:begin + CHANNELS] = packed_q[head]
            for head, j in columns:
                rhs = [0] * physical_k
                begin = index[head]
                rhs[begin:begin + CHANNELS] = scores[head][j]
                assert (head, j) not in actual
                actual[head, j] = dot(lhs, rhs)
        if separate:
            actual.update({(head, 0): dot(packed_q[head], scores[head][0]) for head in range(heads)})
        assert actual == expected
    return len(expected)
