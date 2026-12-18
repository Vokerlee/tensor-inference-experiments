"""Exact shared-activation retention and masked-gradient comparison."""

import argparse
from fractions import Fraction
import gzip
import importlib.util
from itertools import combinations
import json
from pathlib import Path

PARENT = Path(__file__).resolve().parents[1] / "2026-12-18-weight-aligned-pilot-cut"
GROUP_ROWS = 4
GROUPS = 12
BUDGETS = (2, 4)
SUPPORTS = tuple(tuple((start + j) % GROUPS for j in range(4)) for start in range(0, GROUPS, 2)) + (
    tuple(range(GROUPS)),
)


def load():
    spec = importlib.util.spec_from_file_location("rms_pilot", PARENT / "replay.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def group_gram(entries, dot):
    controlled = len(entries) // GROUP_ROWS
    result = [[0] * controlled for _ in range(controlled)]
    for i, a in enumerate(entries):
        for j in range(i + 1):
            b = entries[j]
            term = sum(
                sign * other * dot(x, y) * dot(g, h)
                for sign, x, g in a for other, y, h in b
            )
            gi, gj = i // GROUP_ROWS, j // GROUP_ROWS
            result[gi][gj] += term
            if j != i:
                result[gj][gi] += term
    return result


def quadratic(gram, members):
    return sum(gram[i][j] for i in members for j in members)


def pools(scores, limit, raw, compact):
    live = peak = demotions = 0
    retained = set()
    for i, score in enumerate(scores):
        live += raw
        peak = max(peak, live)
        if len(retained) < limit:
            retained.add(i)
            continue
        weakest = min(retained, key=lambda j: (scores[j], -j), default=i)
        if weakest != i and score > scores[weakest]:
            retained.remove(weakest)
            retained.add(i)
            demotions += 1
        peak = max(peak, live + compact)
        live -= raw
        live += compact
    assert live == len(retained) * raw + (len(scores) - len(retained)) * compact
    return retained, peak, demotions


def rank_scores(source, residual, original, dot):
    values = {"fixed_prefix": [], "residual": [], "forward_weighted": []}
    for start in range(0, len(source), GROUP_ROWS):
        stop = start + GROUP_ROWS
        r = sum(dot(e, e) for e in residual[start:stop])
        g = sum(dot(y, y) for y in original[start:stop])
        values["fixed_prefix"].append(-start)
        values["residual"].append(r)
        values["forward_weighted"].append(r * g)
    return values


def minimum_cover(candidates, targets):
    """Minimum distinct actions whose safe masks cover all late requests."""
    states = {0: ()}
    for seen in range(targets + 1):
        trail = states.get(seen)
        if trail is None:
            continue
        for mask, label in candidates.items():
            covered = seen | mask
            if covered == seen:
                continue
            proposed = trail + ((mask, label),)
            existing = states.get(covered)
            if existing is None or (len(proposed), proposed) < (len(existing), existing):
                states[covered] = proposed
    return states.get(targets)


def early_hints(feasible):
    full = (1 << len(SUPPORTS)) - 1
    trials = {}
    for divisor in (64, 128, 256):
        threshold = Fraction(1, divisor**2)
        candidates = {}
        for (frozen, _, _), exact in feasible:
            mask = sum(1 << i for i, error in enumerate(frozen) if error <= threshold)
            if mask:
                candidates.setdefault(mask, exact)
        first = tuple(i for i, support in enumerate(SUPPORTS) if 0 in support)
        second = tuple(i for i, support in enumerate(SUPPORTS) if 0 not in support)
        cover = minimum_cover(candidates, full)
        marker = sum(1 << i for i in first)
        trials[divisor] = dict(
            bits=(len(cover) - 1).bit_length() if cover is not None else None,
            codebook=cover,
            group_zero_hint=any(candidate & marker == marker for candidate in candidates)
                            and any(candidate & (full ^ marker) == (full ^ marker) for candidate in candidates),
            impossible=[i for i in range(len(SUPPORTS)) if not any(mask & (1 << i) for mask in candidates)],
        )
        assert len(first) + len(second) == len(SUPPORTS)
    return trials


def results_for_width(model, source, matrix, bias, bits):
    error = [model.encoded(row, bits) for row in source]
    original = [[model.dot(w, x) + b for w, b in zip(matrix, bias, strict=True)] for x in source]
    rounded = [[x + dx for x, dx in zip(row, delta, strict=True)] for row, delta in zip(source, error, strict=True)]
    new = [[model.dot(w, x) + b for w, b in zip(matrix, bias, strict=True)] for x in rounded]
    reference = group_gram([[(1, x, y)] for x, y in zip(source, original, strict=True)], model.dot)
    frozen = group_gram([[(1, e, y)] for e, y in zip(error, original, strict=True)], model.dot)
    coupled = group_gram(
        [[(1, x_new, y_new), (-1, x, y)]
         for x_new, y_new, x, y in zip(rounded, new, source, original, strict=True)], model.dot)
    reference_energy = tuple(quadratic(reference, mask) for mask in SUPPORTS)
    assert min(reference_energy) > 0
    direct = [sum((a - b)**2 for a, b in zip(y, z, strict=True)) for y, z in zip(original, new, strict=True)]
    output_energy = sum(model.dot(y, y) for y in original)
    scores = rank_scores(source, error, original, model.dot)
    raw = GROUP_ROWS * model.storage(16, len(source[0]))
    compact = GROUP_ROWS * model.storage(bits, len(source[0]))

    def evaluate(exact):
        remaining = [tuple(i for i in mask if i not in exact) for mask in SUPPORTS]
        f = tuple(Fraction(quadratic(frozen, members), norm)
                  for members, norm in zip(remaining, reference_energy, strict=True))
        c = tuple(Fraction(quadratic(coupled, members), norm)
                  for members, norm in zip(remaining, reference_energy, strict=True))
        assert min(f + c) >= 0
        direct_error = sum(value for i, value in enumerate(direct) if i // GROUP_ROWS not in exact)
        return f, c, Fraction(direct_error, output_energy)

    def brief(outcome):
        frozen_queries, complete_queries, forward = outcome
        return dict(frozen=list(map(float, frozen_queries)), coupled=list(map(float, complete_queries)),
                    forward=float(forward))

    settings = {}
    for limit in BUDGETS:
        cap = len(scores["residual"]) * compact + limit * (raw - compact) + raw + compact
        feasible = [(evaluate(set(exact)), exact)
                    for size in range(limit + 1) for exact in combinations(range(GROUPS), size)]
        strong_before = min(feasible, key=lambda item: (max(item[0][0]), sum(item[0][0]), item[1]))
        strong_shared = min(feasible, key=lambda item: (max(item[0][1]), sum(item[0][1]), item[1]))
        strong_after = [min(table[0][i] for table, _ in feasible) for i in range(len(SUPPORTS))]
        methods = {
            "fixed_low": dict(outcomes=brief(evaluate(set())), peak=GROUPS * compact + raw),
            "exact_bf16": dict(outcomes=brief(evaluate(set(range(GROUPS)))), peak=GROUPS * raw),
            "software_before": dict(outcomes=brief(strong_before[0]), exact=strong_before[1]),
            "software_shared": dict(outcomes=brief(strong_shared[0]), exact=strong_shared[1]),
            "software_after": dict(known_support=list(map(float, strong_after)), raw_reveal=GROUPS * raw),
        }
        for name, tally in scores.items():
            kept, peak, demotions = pools(tally, limit, raw, compact)
            assert peak <= cap and len(kept) == limit
            outcome = evaluate(kept)
            assert all(a <= b for a, b in zip(strong_after, outcome[0], strict=True))
            assert max(strong_before[0][0]) <= max(outcome[0])
            assert max(strong_shared[0][1]) <= max(outcome[1])
            methods[name] = dict(outcomes=brief(outcome), peak=peak, exact=sorted(kept), demotions=demotions)
        settings[limit] = dict(cap=cap, final=GROUPS * compact + limit * (raw - compact),
                               methods=methods, hints=early_hints(feasible))
    return dict(raw_bytes=raw, compact_bytes=compact, settings=settings)


def controls(model):
    assert group_gram([[(1, (i,), (2,))] for i in range(1, 5)], model.dot) == [[400]]
    signed = [[(i, (1,), (1,))] for i in (1, 0, 0, 0, -1, 0, 0, 0)]
    cancellation = group_gram(signed, model.dot)
    assert quadratic(cancellation, (0, 1)) == 0
    assert quadratic(cancellation, (0,)) == 1
    palette = {0b011: (0,), 0b100: (1,), 0b010: (2,)}
    assert len(minimum_cover(palette, 0b111)) == 2
    assert minimum_cover(palette, 0b1111) is None
    assert pools((1, 2, 3), 1, 8, 4) == ({2}, 24, 2)
    assert pools((5, 1, 2), 1, 8, 4) == ({0}, 24, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = load()
    controls(model)
    matrix, source, bias, _, metadata = model.captured(json.loads(model.PROTOCOL.read_text()))
    assert len(source) == GROUPS * GROUP_ROWS and len(source[0]) == 768 and len(matrix) == 128
    outcomes = dict(
        source=metadata, supports=SUPPORTS,
        widths={bits: results_for_width(model, source, matrix, bias, bits) for bits in (8, 6, 4)},
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    data = json.dumps(outcomes, separators=(",", ":"), sort_keys=True).encode()
    args.output.write_bytes(gzip.compress(data, mtime=0))
    print("SHARED", json.dumps(outcomes["widths"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
