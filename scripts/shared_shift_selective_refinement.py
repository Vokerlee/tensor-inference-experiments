"""Find forced output queries and charge selective INT4 certificate refinement."""

import argparse
import gzip
import itertools
import json
from pathlib import Path

from learned_column_observer_inputs import PROTOCOL, captured
from shared_shift_precision_gate import (
    K, HEAD, add, bound_receiver, channel, clip, covering_quantize, dot, expand, fp32,
    groups, maxabs, moments, profile, rounding_radius, suffix_enclosure,
)


SIZES = (32, 16, 8, 4, 2)
TOLERANCES = (32, 64, 128)
METHOD = "shift_add"


def fail(upper, anchor, divisor):
    return [i for i, value in enumerate(upper) if value * divisor > anchor]


def certified(indexes, bounds, lowers, errors, refs, divisor):
    anchor = max(max(lowers), max((refs[i] for i in indexes), default=0))
    upper = max(errors[i] if i in indexes else v for i, v in enumerate(bounds))
    return upper * divisor <= anchor


def optimal_exact(bounds, lowers, errors, refs, divisor):
    """Return a minimum set of exact lane disclosures, if one can pass."""
    full_anchor = max(refs)
    if max(errors) * divisor > full_anchor:
        return None
    forced = set(fail(bounds, full_anchor, divisor))
    if certified(forced, bounds, lowers, errors, refs, divisor):
        return forced
    return forced | {refs.index(full_anchor)}


def ranked_queries(bounds, lowers, uppers, errors, refs, divisor, strategy):
    selected = set()
    while not certified(selected, bounds, lowers, errors, refs, divisor):
        anchor = max(max(lowers), max((refs[i] for i in selected), default=0))
        max_possible = max(refs[i] if i in selected else uppers[i] for i in range(len(refs)))
        if any(errors[i] * divisor > max_possible for i in selected):
            return None
        if len(selected) == len(bounds):
            return None
        left = [i for i in range(len(bounds)) if i not in selected]
        if strategy == "anchor" and max_possible > anchor:
            pick = max(left, key=lambda i: (uppers[i], bounds[i], -i))
        else:
            pick = max(left, key=lambda i: (bounds[i], uppers[i], -i))
        selected.add(pick)
    return len(selected)


def controls():
    cases = [(u, l, e, r) for u, l, e, r in itertools.product(range(3), repeat=4)
             if e <= u and l <= r]
    masks = [set(i for i in range(3) if (mask >> i) & 1) for mask in range(8)]
    checked = exceptions = 0
    for data in itertools.product(cases, repeat=3):
        upper, lower, errors, refs = [list(c) for c in zip(*data, strict=True)]
        for divisor in (1, 2):
            feasible = [len(mask) for mask in masks if certified(mask, upper, lower, errors, refs, divisor)]
            current = optimal_exact(upper, lower, errors, refs, divisor)
            chosen = None if current is None else len(current)
            assert chosen == min(feasible, default=None)
            if current is not None:
                assert certified(current, upper, lower, errors, refs, divisor)
                exceptions += len(current) > len(fail(upper, max(refs), divisor))
            checked += 1
    assert exceptions > 0
    return dict(checked=checked, anchor_needed=exceptions)


def prefix_values(source, weights, offsets, exponent):
    head = []
    for row, bias in zip(weights, offsets, strict=True):
        prefix = fp32(bias, exponent)
        for k in range(0, HEAD, 128):
            prefix = fp32(prefix + dot(row[k:k+128], source[k:k+128]), exponent)
        head.append(prefix)
    return head


def row_inputs(source, weights, offsets, exponent):
    tail = source[HEAD:]
    inputs = []
    head = prefix_values(source, weights, offsets, exponent)
    for row, bias, prefix in zip(weights, offsets, head, strict=True):
        wide_parts = (dot(row[HEAD:HEAD+128], tail[:128]), dot(row[HEAD+128:], tail[128:]))
        inputs.append((prefix, bias, wide_parts))
    return tail, inputs


def inspect(source, weights, offsets, coefficient, exponent, needed_sizes, bits):
    tail, shared = row_inputs(source, weights, offsets, exponent)
    approximated = covering_quantize(tail, bits)
    residual = [q - x for x, q in zip(tail, approximated, strict=True)]
    inputs = [(*prefix, dot(row[HEAD:], approximated)) for prefix, row in zip(shared, weights, strict=True)]
    records = {}
    for size in needed_sizes:
        operands = [list(map(moments, groups(vector, size))) for vector in (tail, approximated, residual)]
        records[size] = [channel(*setup, operands, w, exponent)
                         for setup, w in zip(inputs, coefficient[size], strict=True)]
    assert all([x["observed"] for x in records[32]] == [y["observed"] for y in rows]
               for rows in records.values())
    return records


def refine(records, divisor, kind):
    bound_id = 1 if kind == "two" else 2
    upper = [lane["bounds"][METHOD][bound_id] for lane in records[32]]
    lower = [lane["bounds"][METHOD][3] for lane in records[32]]
    result = []
    for size in SIZES:
        failing = fail(upper, max(lower), divisor)
        selected = range(len(upper)) if size == 32 else failing
        for i in selected:
            block = records[size][i]["bounds"][METHOD]
            upper[i] = min(upper[i], block[bound_id])
            lower[i] = max(lower[i], block[3])
        failing = fail(upper, max(lower), divisor)
        result.append(dict(group=size, queried=len(selected), remaining=len(failing),
                           anchor=max(lower), error=max(upper)))
    return result


def call_summary(records):
    values = records[32]
    errors = [lane["observed"][1] for lane in values]
    refs = [lane["observed"][2] for lane in values]
    lower = [lane["bounds"][METHOD][3] for lane in values]
    upper = [lane["bounds"][METHOD][1] for lane in values]
    ref_upper = [lane["reference_upper"][METHOD] for lane in values]
    result = {}
    for divisor in TOLERANCES:
        minimum = optimal_exact(upper, lower, errors, refs, divisor)
        forced = fail(upper, max(refs), divisor)
        result[divisor] = dict(
            base_count=len(fail(upper, max(lower), divisor)),
            min_queries=None if minimum is None else len(minimum),
            forced_count=len(forced), forced_indices=forced,
            true_bad=len(fail(errors, max(refs), divisor)),
            exact_anchor=max(refs), baseline_anchor=max(lower),
            error_first=ranked_queries(upper, lower, ref_upper, errors, refs, divisor, "error"),
            anchor_first=ranked_queries(upper, lower, ref_upper, errors, refs, divisor, "anchor"),
            joint=refine(records, divisor, "joint"),
            pair=refine(records, divisor, "two"),
        )
    return result


def service_counts(rows):
    report = []
    for divisor, kind, rate, raw_ready in itertools.product(TOLERANCES, ("pair", "joint"),
                                                           (4096, 16384, 65536), (0, 2, 4)):
        base_finish = max(4, raw_ready) + 2
        vectors = 2 if kind == "pair" else 3
        metrics = dict(pass_numerical=0, conditional_frontier_win=0,
                       conditional_frontier_tie=0, same_deadline=0,
                       strict_deadline=0, late=0)
        for row in rows:
            stages = row["results"][divisor][kind]
            costs = []
            for stage in stages:
                terms = vectors * (K // stage["group"]) * stage["queried"]
                costs.append(terms)
                if stage["remaining"] == 0:
                    metrics["pass_numerical"] += 1
                    slow = raw_ready + 1 + sum((n + rate - 1) // rate for n in costs)
                    ideal = raw_ready + 1 + (sum(costs) + rate - 1) // rate
                    scheduled = max(4, slow) + 1
                    optimistic = max(4, ideal) + 1
                    metrics["same_deadline"] += scheduled == base_finish
                    metrics["strict_deadline"] += scheduled < base_finish
                    metrics["late"] += scheduled > base_finish
                    metrics["conditional_frontier_win"] += optimistic < base_finish
                    metrics["conditional_frontier_tie"] += optimistic == base_finish
                    break
        report.append(dict(divisor=divisor, method=kind, rate=rate, raw_ready=raw_ready, **metrics))
    return report


def plateau_summary(records, peak_floor, pressure):
    output = {}
    for size, panel in records.items():
        if size not in (32, 16, 8):
            continue
        out = {}
        for divisor, selected in pressure.items():
            obs = [panel[i]["bounds"][METHOD] for i in selected]
            assert obs
            anchor = max(lane[3] for lane in obs)
            viable = anchor >= peak_floor and max(lane[1] for lane in obs) * divisor <= anchor
            full_anchor = max(lane["bounds"][METHOD][3] for lane in panel)
            from_full = max(lane["bounds"][METHOD][1] for lane in panel) * divisor <= full_anchor
            if viable:
                assert max(lane["observed"][2] for lane in panel) >= peak_floor
                assert max(lane["observed"][1] for lane in panel) * divisor <= anchor
                assert from_full
            out[divisor] = dict(anchor_proved=anchor >= peak_floor, admitted=viable,
                                full_admitted=from_full, vectors=2, lanes=len(selected),
                                terms=2 * (K // size) * len(selected))
        output[size] = out
    return output


def two_moment_gate(prefix, offset, source, residual, weights, exponent):
    """Evaluate before either suffix dot, with no candidate-mass reduction."""
    wide, first = suffix_enclosure(source, weights, METHOD)
    change, _ = suffix_enclosure(residual, weights, METHOD)
    prefix_box = (prefix, prefix)
    wide_round = rounding_radius(maxabs(add(prefix_box, first)), exponent)
    wide_round += rounding_radius(maxabs(add(prefix_box, wide)) + wide_round, exponent)
    narrow_round = rounding_radius(maxabs(add(prefix_box, add(wide, change))), exponent)
    origin = prefix + max(offset, 0)
    wide = add(expand(wide, wide_round), (origin, origin))
    change = expand(change, wide_round + narrow_round)
    width = abs(offset)
    bound = bound_receiver(wide, add(wide, change), change, width)
    return bound, clip(wide[0], width)


def preissue(source, head, offsets, coefficient, exponent, bits, peaks, filters):
    tail = source[HEAD:]
    narrowed = covering_quantize(tail, bits)
    error = [q - x for x, q in zip(tail, narrowed, strict=True)]
    results = {tier: {} for tier in peaks}
    for size in (32, 16, 8):
        x, e = (list(map(moments, groups(vector, size))) for vector in (tail, error))
        for tier, floor in peaks.items():
            cases = {}
            for divisor, selected in filters[tier].items():
                values = [two_moment_gate(head[i], offsets[i], x, e, coefficient[size][i], exponent)
                          for i in selected]
                bound = max(v[0] for v in values)
                anchor = max(v[1] for v in values)
                cases[divisor] = dict(admitted=anchor >= floor and bound * divisor <= anchor,
                                      anchor=anchor, bound=bound, lanes=len(selected),
                                      terms=2 * (K // size) * len(selected))
            results[tier][size] = cases
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = controls()
    spec = json.loads(PROTOCOL.read_bytes())
    weights, inputs, offsets, _, info = captured(spec)
    assert len(weights) == 128 and all(len(w) == HEAD + K for w in weights)
    exponent = info["common_exponent"]
    coefficient = {size: [list(map(profile, groups(w[HEAD:], size))) for w in weights]
                   for size in SIZES}
    widths = list(map(abs, offsets))
    assert max(widths) > 0
    peaks = {divisor: -(-max(widths) // divisor) for divisor in (1, 2, 4, 8)}
    filters = {tier: {divisor: fail(widths, peak, divisor) for divisor in TOLERANCES}
               for tier, peak in peaks.items()}
    rows = []
    for i, source in zip(info["selected"], inputs, strict=True):
        head = prefix_values(source, weights, offsets, exponent)
        attempted = {bits: preissue(source, head, offsets, coefficient, exponent, bits, peaks, filters)
                     for bits in (4, 8)}
        records = inspect(source, weights, offsets, coefficient, exponent, SIZES, 4)
        narrow = inspect(source, weights, offsets, coefficient, exponent, (32, 16, 8), 8)
        for bits, views in ((4, records), (8, narrow)):
            actual_error = max(lane["observed"][1] for lane in views[32])
            actual_amplitude = max(lane["observed"][2] for lane in views[32])
            for sizes in attempted[bits].values():
                for tests in sizes.values():
                    for divisor, trial in tests.items():
                        if trial["admitted"]:
                            assert actual_error * divisor <= trial["anchor"] <= actual_amplitude
        prefilters = {tier: {4: plateau_summary(records, peak, filters[tier]),
                             8: plateau_summary(narrow, peak, filters[tier])}
                      for tier, peak in peaks.items()}
        rows.append(dict(row=i, results=call_summary(records), plateau=prefilters[1],
                         relaxed={tier: modes for tier, modes in prefilters.items() if tier != 1},
                         causal=attempted))
    output = dict(checks=checks, capture=info, rows=rows, service=service_counts(rows),
                  width_filter=filters[1], relaxed_filters={tier: value for tier, value in filters.items()
                                                           if tier != 1})
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "records.json.gz").write_bytes(
        gzip.compress(json.dumps(output, allow_nan=False).encode(), mtime=0)
    )
    print(checks, "captured rows", len(rows), flush=True)


if __name__ == "__main__":
    main()
