"""Verify exact and interval-budget optima with an independent half-menu search."""

import argparse
from bisect import bisect_right
from collections import Counter
import gzip
from itertools import product
import json
from pathlib import Path

from attention_selective_precision import CAPTURE, PROTOCOL, WIDE
from attention_value_certificate import heads
from audit_attention_value_certificate import enclosure, residual, summarize


def residue(p, bits, method):
    if method == "nearest":
        return residual(p, len(p), bits)
    cap = (1 << bits) - 1
    step = 1
    while max(p) > cap * step:
        step *= 2
    mass = quantized = 0
    e = []
    for x in p:
        mass += x
        prefix = (2 * mass + step) // (2 * step)
        code = prefix - quantized
        assert 0 <= code <= cap and x // step <= code <= -(-x // step)
        e.append(step * code - x)
        quantized = prefix
    return e


def facts(row, values, width, formats, metadata, mode):
    result = []
    for j, tile in enumerate(values):
        p = row[j * width:j * width + len(tile)]
        block = {}
        cols = list(zip(*tile, strict=True))
        for fmt in formats:
            e = [0] * len(p) if fmt == WIDE else residue(p, fmt, mode)
            actual = tuple(sum(a*b for a, b in zip(e, col, strict=True)) for col in cols)
            low, high = enclosure(e, metadata[j], True)
            assert all(a <= y <= b for a, y, b in zip(low, actual, high, strict=True))
            block[fmt] = ((WIDE - fmt) * len(p), dict(
                exact=(*actual, *[-y for y in actual]),
                signed=(*high, *[-a for a in low]),
                symmetric=tuple(max(abs(a), abs(b)) for a, b in zip(low, high, strict=True))))
        result.append(block)
    return result


def aggregate(options, plan, test):
    selected = [tile[fmt] for tile, fmt in zip(options, plan, strict=True)]
    return sum(x[0] for x in selected), tuple(map(sum, zip(*(x[1][test] for x in selected), strict=True)))


def halves(options, low, high, test, dimension):
    if low == high:
        return [(0, (0,) * dimension)]
    records = []
    for combination in product(*(tile.values() for tile in options[low:high])):
        score = sum(z[0] for z in combination)
        totals = tuple(map(sum, zip(*(z[1][test] for z in combination), strict=True)))
        records.append((score, totals))
    return sorted(records, reverse=True)


def thresholds(right, dimension):
    arrays = []
    for j in range(dimension):
        ordered = sorted((v[j], i) for i, (_, v) in enumerate(right))
        limits = []
        sets = [0]
        for value, item in ordered:
            limits.append(value)
            sets.append(sets[-1] | (1 << item))
        arrays.append((limits, sets))
    return arrays


def independent_optimum(options, test, cap):
    dim = len(options[0][WIDE][1][test])
    middle = len(options) // 2
    right = halves(options, middle, len(options), test, dim)
    left = halves(options, 0, middle, test, dim)
    ranges = thresholds(right, dim)
    best = 0
    for score, candidates in left:
        if score + right[0][0] <= best:
            break
        possible = (1 << len(right)) - 1
        for partial, (limits, bitsets) in zip(candidates, ranges, strict=True):
            possible &= bitsets[bisect_right(limits, cap - partial)]
            if not possible:
                break
        if possible:
            first = (possible & -possible).bit_length() - 1
            best = max(best, score + right[first][0])
    return best


def check_stream(options, selected, cap):
    total = [0] * len(options[0][WIDE][1]["signed"])
    for choices, fmt in zip(options, selected, strict=True):
        costs = []
        for kind, (saved, vectors) in choices.items():
            trial = [a + b for a, b in zip(total, vectors["signed"], strict=True)]
            if all(x <= cap for x in trial):
                costs.append((saved, -kind, trial))
        _, selected_kind, total = max(costs)
        assert fmt == -selected_kind


def verify_budget(row, options, sizes, cap, key, counts, examples):
    names = ("symmetric", "signed", "exact", "stream")
    all_scores = {}
    for test in names:
        constraint = "signed" if test == "stream" else test
        score, selected = row["best"][test]
        actual_score, aggregate_bound = aggregate(options, selected, constraint)
        exact_score, actual_error = aggregate(options, selected, "exact")
        assert score == actual_score == exact_score
        assert max(aggregate_bound) <= cap and max(actual_error) <= cap
        if test == "stream":
            check_stream(options, selected, cap)
        else:
            assert score == independent_optimum(options, test, cap)
        count4 = sum(n for n, fmt in zip(sizes, selected, strict=True) if fmt == 4)
        count8 = sum(n for n, fmt in zip(sizes, selected, strict=True) if fmt == 8)
        for name, value in (("saved_bits", score), ("keys_4", count4), ("keys_8", count8), ("active_rows", score > 0)):
            counts[f"{key}/{test}/{name}"] += value
        all_scores[test] = score
        if constraint != "symmetric":
            for i, fmt in enumerate(selected):
                if fmt == WIDE:
                    continue
                removed = options[i][fmt][1][constraint]
                if any(a - b > cap for a, b in zip(aggregate_bound, removed, strict=True)):
                    counts[f"{key}/{test}/one_tile_removed_fails"] += 1
                    examples.setdefault(f"{key}/{test}/unsafe_subset",
                                        dict(mask=selected, removed=i, limit=cap, sizes=sizes))
                    break
    assert all_scores["symmetric"] <= all_scores["signed"] <= all_scores["exact"]
    assert all_scores["stream"] <= all_scores["signed"]
    counts[f"{key}/rows"] += 1
    counts[f"{key}/all_keys"] += sum(sizes)
    counts[f"{key}/signed_beats_symmetric"] += all_scores["signed"] > all_scores["symmetric"]
    counts[f"{key}/global_beats_stream"] += all_scores["signed"] > all_scores["stream"]


def finite_witness():
    # Two equal probability tiles. With the common U4 grid the
    # tile mass decreases by 4 ticks in each, with opposite receivers.
    p = [29, 1, 1, 1, 29, 1, 1, 1]
    e = residual(p, 4, 4)
    assert e == [-1] * 8
    first, last = sum(e[:4]), -sum(e[4:])
    assert (first, last, first + last) == (-4, 4, 0)
    return dict(p=p, denominator=64, values=[1] * 4 + [-1] * 4, error_ticks=[first, last], tolerance_ticks=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    spec, capture = (json.loads(path.read_bytes()) for path in (PROTOCOL, CAPTURE))
    saved = iter(json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))["cases"])
    counts = Counter()
    examples = {}
    rows = tests = 0
    for head, probabilities, v, _, _ in heads(capture):
        amplitude = max(max(map(abs, row)) for row in v)
        for width in capture["key_tiles"]:
            tiles = [v[i:i + width] for i in range(0, len(v), width)]
            meta = [summarize(tile, [list(range(len(tile)))]) for tile in tiles]
            sizes = list(map(len, tiles))
            for method, (query, row) in product(spec["methods"], enumerate(probabilities)):
                stored = next(saved)
                assert (stored["head"], stored["query"], stored["width"], stored["method"]) == (head, query, width, method)
                assert sizes == stored["sizes"]
                rows += 1
                formats = sorted({fmt for menu in spec["menus"][str(width)] for fmt in menu})
                observations = facts(row, tiles, width, formats, meta, method)
                for (menu, k), result in zip(product(spec["menus"][str(width)], spec["tolerance_denominators"]),
                                             stored["budgets"], strict=True):
                    assert (result["menu"], result["denominator"]) == (menu, k)
                    options = [{fmt: tile[fmt] for fmt in menu} for tile in observations]
                    name = f"{width}/{method}/" + "-".join(map(str, menu)) + f"/{k}"
                    cap = sum(row) * amplitude // k
                    verify_budget(result, options, sizes, cap, name, counts, examples)
                    tests += 1
    assert next(saved, None) is None
    report = dict(rows=rows, budgets=tests, counts=counts, finite_witness=finite_witness(), examples=examples)
    (target / "audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "examples"}), flush=True)


if __name__ == "__main__":
    main()
