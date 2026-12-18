"""Exact one-bit codebook and release-capacity comparison."""

import argparse
from fractions import Fraction
import gzip
from hashlib import sha256
import importlib.util
from itertools import combinations, combinations_with_replacement
import json
from pathlib import Path
from zipfile import ZipFile

PARENT = Path(__file__).resolve().parents[1] / "2026-12-18-shared-activation-late-gradient"
N = 12
LIMIT = 4
LOCAL = 32
BACKING = 16
ELEMENTS_PER_TICK = 128
ELEMENTS = 4 * 768


def previous():
    spec = importlib.util.spec_from_file_location("shared_gradient", PARENT / "replay.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = PARENT / "evidence.zip"
    assert sha256(path.read_bytes()).hexdigest() == "e29f03778c3bafcf88ef7274c461a298920257cee66b73f282e3b38fa70aa512"
    with ZipFile(path) as capsule:
        return module, json.loads(gzip.decompress(capsule.read("report.json.gz")))


def actions(shared, model, sources, matrix, bias):
    error = [model.encoded(row, 8) for row in sources]
    original = [[model.dot(w, x) + b for w, b in zip(matrix, bias, strict=True)] for x in sources]
    compact = [[x + dx for x, dx in zip(row, delta, strict=True)] for row, delta in zip(sources, error, strict=True)]
    new = [[model.dot(w, x) + b for w, b in zip(matrix, bias, strict=True)] for x in compact]
    reference = shared.group_gram([[(1, x, y)] for x, y in zip(sources, original, strict=True)], model.dot)
    frozen = shared.group_gram([[(1, e, y)] for e, y in zip(error, original, strict=True)], model.dot)
    coupled = shared.group_gram(
        [[(1, x_new, y_new), (-1, x, y)]
         for x_new, y_new, x, y in zip(compact, new, sources, original, strict=True)], model.dot,
    )
    scales = [shared.quadratic(reference, mask) for mask in shared.SUPPORTS]
    result = []
    for count in range(N + 1):
        for chosen in combinations(range(N), count):
            tails = [tuple(i for i in mask if i not in chosen) for mask in shared.SUPPORTS]
            masks = [sum(1 << i for i, (tail, norm) in enumerate(zip(tails, scales, strict=True))
                         if shared.quadratic(errors, tail) * 128**2 <= norm)
                     for errors in (frozen, coupled)]
            result.append((sum(1 << i for i in chosen), *masks))
    return result


def ticks(amount, rate):
    return (amount + rate - 1) // rate


def branch(mask, union, reveal, raw, compact, materialize):
    live = peak = 0

    def append(records):
        nonlocal live, peak
        for exact in records:
            peak = max(peak, live + raw + (0 if exact else compact))
            live += raw if exact else compact

    append(bool(union & (1 << i)) for i in range(reveal))
    demote = ((union & ~mask) & ((1 << reveal) - 1)).bit_count()
    if demote:
        peak = max(peak, live + compact)
        live -= demote * (raw - compact)
    append(bool(mask & (1 << i)) for i in range(reveal, N))
    exact = mask.bit_count()
    assert live == exact * raw + (N - exact) * compact
    settled = live
    for i in range(N):
        if mask & (1 << i):
            live -= raw
        else:
            if materialize:
                peak = max(peak, live + raw)
            live -= compact
    assert live == 0
    compressed = N - exact
    local = N * ticks(raw, LOCAL) + exact * ticks(raw, LOCAL)
    local += compressed * (ticks(raw, LOCAL) + 2 * ticks(compact, LOCAL))
    if materialize:
        local += 2 * compressed * ticks(raw, LOCAL)
    return dict(peak=peak, serial=local + 2 * compressed * ticks(ELEMENTS, ELEMENTS_PER_TICK),
                settled=settled, demotions=demote)


def controls():
    raw, compact = 8, 4
    first, second = 1, 2
    assert branch(first, first | second, 0, raw, compact, False)["demotions"] == 0
    assert branch(first, first | second, 2, raw, compact, False)["demotions"] == 1
    assert branch(first, first | second, N, raw, compact, False)["peak"] == 64
    assert branch(first, first, 0, raw, compact, True)["peak"] == 60


def routes(options, target, concrete):
    if concrete is None:
        return [(a, b) for (a, x), (b, y) in combinations_with_replacement(options, 2)
                if x | y == target]
    other = target ^ concrete
    return [(a, b) for a, x in options if x & concrete == concrete
            for b, y in options if y & other == other]


def frontier(pairs, raw, compact, cap, materialize):
    result = []
    for reveal in range(N + 1):
        minimum = None
        best_feasible = None
        for a, b in pairs:
            states = [branch(mask, a | b, reveal, raw, compact, materialize) for mask in (a, b)]
            worst = max(row["peak"] for row in states)
            service = max(row["serial"] for row in states)
            choice = dict(reveal=reveal, worst_peak=worst, worst_serial=service,
                          masks=(a, b), branches=states)
            if minimum is None or (worst, service) < (minimum["worst_peak"], minimum["worst_serial"]):
                minimum = choice
            if worst <= cap and (best_feasible is None or
                                 (service, worst) < (best_feasible["worst_serial"], best_feasible["worst_peak"])):
                best_feasible = choice
        result.append(dict(minimum=minimum, feasible=best_feasible))
    return result


def strongest_fixed(actions, target, raw, compact, cap, materialize):
    alternatives = [
        dict(mask=mask, **branch(mask, mask, 0, raw, compact, materialize))
        for mask, quality in actions if quality == target
    ]
    minimum = min(alternatives, key=lambda row: (row["peak"], row["serial"], row["mask"]))
    fastest = min((row for row in alternatives if row["peak"] <= cap),
                  key=lambda row: (row["serial"], row["peak"], row["mask"]), default=None)
    return dict(minimum=minimum, feasible=fastest)


def exact_controls(raw, cap):
    # All groups are the same size. Use exact immutable spill and test
    # every possible static placement under the common cap and read order.
    possible = []
    for mask in range(1 << N):
        live = peak = 0
        for i in range(N):
            peak = max(peak, live + raw)
            if mask & (1 << i):
                live += raw
        for i in range(N):
            if mask & (1 << i):
                live -= raw
            else:
                peak = max(peak, live + raw)
        assert live == 0
        if peak <= cap:
            possible.append((N - mask.bit_count(), peak, mask))
    missing, peak, mask = min(possible)
    base = 2 * N * ticks(raw, LOCAL)
    return dict(missing=missing, peak=peak, mask=mask, backing_bytes=2 * missing * raw,
                backing_serial=base + 2 * missing * (ticks(raw, LOCAL) + ticks(raw, BACKING)),
                recompute_floor=base + missing * ticks(raw, LOCAL))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    controls()
    shared, frozen = previous()
    model = shared.load()
    matrix, sources, bias, _, _ = model.captured(json.loads(model.PROTOCOL.read_text()))
    profile = frozen["widths"]["8"]
    raw, compact = profile["raw_bytes"], profile["compact_bytes"]
    cap = profile["settings"][str(LIMIT)]["cap"]
    available = actions(shared, model, sources, matrix, bias)
    target = (1 << len(shared.SUPPORTS)) - 1
    marker = sum(1 << i for i, mask in enumerate(shared.SUPPORTS) if 0 in mask)
    result = dict(arena=cap, exact=exact_controls(raw, cap), variants={}, fixed={})
    for index, name in enumerate(("frozen", "coupled"), start=1):
        all_options = [(row[0], row[index]) for row in available if row[index]]
        options = [(mask, quality) for mask, quality in all_options if mask.bit_count() <= LIMIT]
        assert not any(mask == target for _, mask in options)
        for materialize in (False, True):
            key = f"{name}/{'materialized' if materialize else 'streamed'}"
            result["fixed"][key] = strongest_fixed(all_options, target, raw, compact, cap, materialize)
        for label, marker_rule in (("flexible", None), ("concrete", marker)):
            pairs = routes(options, target, marker_rule)
            for materialize in (False, True):
                key = f"{name}/{label}/{'materialized' if materialize else 'streamed'}"
                series = frontier(pairs, raw, compact, cap, materialize)
                result["variants"][key] = dict(pairs=len(pairs), series=series)
                print("RELEASE", key, len(pairs),
                      [None if row["minimum"] is None else row["minimum"]["worst_peak"] for row in series],
                      [None if row["feasible"] is None else row["feasible"]["worst_serial"] for row in series],
                      flush=True)
    print("EXACT", json.dumps(result["exact"], sort_keys=True), flush=True)
    print("FIXED", json.dumps(result["fixed"], sort_keys=True), flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    data = json.dumps(result, separators=(",", ":"), sort_keys=True).encode()
    args.output.write_bytes(gzip.compress(data, mtime=0))


if __name__ == "__main__":
    main()
