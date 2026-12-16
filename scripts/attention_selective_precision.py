"""Select low-bit PV operands with a joint signed output tolerance."""

import argparse
from fractions import Fraction
import gzip
from itertools import product
import json
from pathlib import Path

from attention_pivot_rounding import prefix_round
from attention_value_certificate import PROTOCOL as CAPTURE, ROOT, codes, heads, interval, value_summary


PROTOCOL = ROOT / "data/attention-selective-precision-20261216/protocol.json"
WIDE = 32


def esum(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def probability_error(p, precision, method):
    if method == "nearest":
        return codes(p, precision, len(p))
    cap = (1 << precision) - 1
    needed = (max(p) + cap - 1) // cap
    step = 1 << (max(1, needed) - 1).bit_length()
    narrow = prefix_round([Fraction(x, step) for x in p], [0] * len(p))
    assert all(0 <= q <= cap for q in narrow)
    return [step * q - x for q, x in zip(narrow, p, strict=True)]


def tile_profiles(row, width, formats, mode, summaries):
    zero = (0,) * len(summaries[0][0][0])
    groups = []
    for i, (values, stats) in enumerate(summaries):
        start = i * width
        p = row[start:start + len(values)]
        facts = {}
        for fmt in formats:
            if fmt == WIDE:
                facts[fmt] = dict(exact=zero, low=zero, high=zero)
            else:
                e = probability_error(p, fmt, mode)
                exact = tuple(sum(a*b for a, b in zip(e, col, strict=True)) for col in zip(*values, strict=True))
                lo, hi = interval(e, [stats], True)
                facts[fmt] = dict(exact=exact, low=lo, high=hi)
        assert 0 < len(p) <= width
        groups.append((len(p), facts))
    return groups


def menu(groups, formats, evidence):
    packed = []
    for size, facts in groups:
        options = {}
        for fmt in formats:
            row = facts[fmt]
            if evidence == "exact":
                vector = (*row["exact"], *(-x for x in row["exact"]))
            elif evidence == "signed":
                vector = (*row["high"], *(-x for x in row["low"]))
            else:
                vector = tuple(max(abs(a), abs(b)) for a, b in zip(row["low"], row["high"], strict=True))
            options[fmt] = ((WIDE - fmt) * size, vector)
        packed.append(options)
    return packed


def greedy(choices, cap):
    state = (0,) * len(next(iter(choices[0].values()))[1])
    plan = []
    score = 0
    for options in choices:
        for fmt, (saved, add) in options.items():
            trial = esum(state, add)
            if max(trial) <= cap:
                plan.append(fmt)
                state = trial
                score += saved
                break
    return score, plan


def optimum(choices, cap):
    best, output = greedy(choices, cap)
    count = len(choices)
    # High-payload tiles first. Order has no effect on a mask's admission.
    order = sorted(range(count), key=lambda i: -max(score for score, _ in choices[i].values()))
    ordered = [choices[i] for i in order]
    d = len(next(iter(ordered[0].values()))[1])
    optimism = [(0,) * d] * (count + 1)
    reward = [0] * (count + 1)
    for j in reversed(range(count)):
        values = list(ordered[j].values())
        best_coord = tuple(map(min, zip(*(vector for _, vector in values), strict=True)))
        optimism[j] = esum(optimism[j + 1], best_coord)
        reward[j] = reward[j + 1] + max(score for score, _ in values)

    def visit(i, score, state, prefix):
        nonlocal best, output
        if score + reward[i] <= best:
            return
        if any(a + b > cap for a, b in zip(state, optimism[i], strict=True)):
            return
        if i == count:
            best = score
            output = [WIDE] * count
            for j, fmt in zip(order, prefix, strict=True):
                output[j] = fmt
            return
        for fmt, (saved, vector) in ordered[i].items():
            visit(i + 1, score + saved, esum(state, vector), (*prefix, fmt))

    visit(0, 0, (0,) * d, ())
    return best, output


def configurations(spec, capture):
    for head, rows, values, _, _ in heads(capture):
        for width in capture["key_tiles"]:
            tiles = [values[start:start + width] for start in range(0, len(values), width)]
            descriptors = [(tile, value_summary(tile, list(range(len(tile))))) for tile in tiles]
            for method, (index, row) in product(spec["methods"], enumerate(rows)):
                yield head, index, row, values, width, method, descriptors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    spec, capture = (json.loads(path.read_bytes()) for path in (PROTOCOL, CAPTURE))
    cases = []
    for head, index, row, values, width, method, summaries in configurations(spec, capture):
        formats = sorted({fmt for menu_formats in spec["menus"][str(width)] for fmt in menu_formats})
        groups = tile_profiles(row, width, formats, method, summaries)
        input_scale = sum(row) * max(max(map(abs, vector)) for vector in values)
        conditions = []
        for available, k in product(spec["menus"][str(width)], spec["tolerance_denominators"]):
            cap = input_scale // k
            choices = {source: menu(groups, available, source) for source in ("symmetric", "signed", "exact")}
            best = {source: optimum(options, cap) for source, options in choices.items()}
            best["stream"] = greedy(choices["signed"], cap)
            conditions.append(dict(menu=available, denominator=k, best=best))
        cases.append(dict(head=head, query=index, width=width, method=method, sizes=[n for n, _ in groups],
                          budgets=conditions))
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps({"cases": cases}, separators=(",", ":")).encode(), mtime=0))
    print(json.dumps({"row_settings": len(cases)}, sort_keys=True))


if __name__ == "__main__":
    main()
