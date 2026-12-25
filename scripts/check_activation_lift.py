"""One W8 dot with two A4 activation scales, including matched clipping controls."""

import argparse
from bisect import bisect_left
from collections import Counter
from functools import lru_cache
import json
from math import gcd, sqrt
from pathlib import Path

from archived_grn_fc2_credit import K, N, SPATIAL, load, operands, units
from check_activation_beats import HALF, WIDE, bf16, dot, nearest, project, scale_pair


SCALES = tuple(m << (149 + e - 3) for e in range(-15, 17) for m in range(8, 16))
LEVELS = (12, 14, 15, 16)
MODES = ("cover4", "common", "independent", "shift", "integer", "cover8")


def factors(s, t):
    unit = gcd(s, t)
    return s // unit, t // unit


def legal(s, t, mode):
    a, b = factors(s, t)
    return max(a, b) <= 127 // 7 and (mode == "integer" or (a * b).bit_count() == 1)


@lru_cache(maxsize=512)
def options(first, mode):
    return tuple(t for t in SCALES if legal(first, t, mode))


def closest(target, menu):
    if not menu:
        return target
    i = bisect_left(menu, target)
    return min(menu[max(0, i - 1):i + 1], key=lambda s: (abs(s - target), s))


def select(x, fraction=3, menu=(), levels=LEVELS, limit=7):
    peak = max(map(abs, x))
    assert peak > 0
    candidates = set()
    for level in levels:
        s, _ = scale_pair(peak * level, 16 * limit, fraction)
        candidates.add(closest(s, menu))
    proposals = []
    for scale in candidates:
        code = [max(-limit, min(limit, nearest(v, scale))) for v in x]
        error = sum((v - scale * c) ** 2 for v, c in zip(x, code, strict=True))
        proposals.append((error, scale, code))
    return min(proposals)


def packet(left, right):
    s, t = left[1], right[1]
    a, b = factors(s, t)
    digits = [a * c for c in left[2]] + [b * c for c in right[2]]
    assert max(map(abs, digits)) <= 127
    unit = gcd(s, t)
    assert unit == bf16(unit)
    decoded = [s * c for c in left[2]] + [t * c for c in right[2]]
    assert decoded == [unit * c for c in digits]
    return unit, digits


def transmit(x, counters):
    early, late = x[:HALF], x[HALF:]
    first, independent = select(early), select(late)
    counters["independent_compatible"] += legal(first[1], independent[1], "integer")
    counters["independent_shift"] += legal(first[1], independent[1], "shift")
    result = {
        "cover4": select(x, 7, levels=(16,)),
        "common": select(x, 7),
        "cover8": select(x, 7, levels=(16,), limit=127),
    }
    for mode in ("shift", "integer"):
        second = select(late, menu=options(first[1], mode))
        unit, digits = packet(first, second)
        counters[mode + "_changed_scale"] += second[1] != independent[1]
        counters[mode + "_late_range_exceeded"] += max(map(abs, late)) > 7 * options(first[1], mode)[-1]
        a, b = factors(first[1], second[1])
        counters[mode + "_max_factor"] = max(counters[mode + "_max_factor"], a, b)
        result[mode] = first[0] + second[0], unit, digits
    decoded = [s * c for _, s, cs in (first, independent) for c in cs]
    # The independent control does not promise a single INT8 product.
    result["independent"] = first[0] + independent[0], 1, decoded
    return result


def compare(rows, name):
    def total(k, field):
        return sum(row[k][field] for row in rows)

    baseline = total("common", 1)
    loss = total(name, 1)
    return dict(
        sse_over_common=loss / baseline,
        sse_over_cover=loss / total("cover4", 1),
        input_sse_over_common=total(name, 0) / total("common", 0),
        relative_l2=sqrt(loss / total("reference", 1)),
        wins_vs_common=sum(row[name][1] < row["common"][1] for row in rows),
        losses_vs_common=sum(row[name][1] > row["common"][1] for row in rows),
        lower_source_higher_output=sum(
            row[name][0] < row["common"][0] and row[name][1] > row["common"][1]
            for row in rows
        ),
    )


def evaluate(block):
    data = load(block, range(SPATIAL))
    _, sources, _ = operands(data)
    codes, steps = data[4:6]
    bank = [codes[j * 512:j * 512 + WIDE] for j in range(N)]
    weights = [units(s) for s in steps[::2]]
    assert K == 384 and len(bank) == len(weights) == N == 96
    assert max(max(map(abs, row)) for row in bank) <= 127
    rows, counters = [], Counter()
    for source in sources:
        x = [bf16(v) for v in source[:WIDE]]
        targets = project(bank, x)
        energy = sum((u * z) ** 2 for u, z in zip(weights, targets, strict=True))
        row = dict(reference=(0, energy))
        for mode, (source_error, scale, digits) in transmit(x, counters).items():
            predicted = project(bank, digits)
            if mode != "independent":
                assert max(map(abs, digits)) <= 127
                assert max(map(abs, predicted)) <= WIDE * 127 ** 2 < 2 ** 31
            error = sum((u * (scale * p - z)) ** 2
                        for u, p, z in zip(weights, predicted, targets, strict=True))
            row[mode] = source_error, error
        rows.append(row)
    assert len(rows) == SPATIAL
    return dict(block=block, counts=counters, rows=len(rows), hashes=data[-1],
                policies={key: compare(rows, key) for key in MODES})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Check every legal pair with both signed extrema, before opening the capture.
    for s in SCALES:
        for t in options(s, "integer"):
            packet((0, s, [-7, 7]), (0, t, [7, -7]))
    results = []
    for block in (0, 1, 2):
        results.append(evaluate(block))
        print(f"Verified block {block}", flush=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
