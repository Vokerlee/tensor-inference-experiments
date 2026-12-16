"""Independently verify compact numerical and transfer certificates."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from itertools import product
import json
from math import ceil, isqrt
from pathlib import Path
from zipfile import ZipFile

from audit_attention_packet_selection import CAPTURE, compile_choices, e4, heads, prepare
from audit_attention_shared_staging import completion, prepare_graph
from audit_attention_value_certificate import enclosure, summarize


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/attention-common-path-guard-20261216/protocol.json"
TIMING = ROOT / "data/attention-shared-staging-20261216/protocol.json"
ARCHIVE = ROOT / "reports/statistics/2026-12-16-attention-joint-packets/evidence.zip"
MODES = ("range", "moment", "center", "hull", "grouped")


def routes(length):
    def visit(at, run, prefix):
        if at == length:
            yield prefix
            return
        if run != 2:
            end = min(length, at + 256)
            yield from visit(end, 1, (*prefix, (at, end, "direct")))
        end = min(length, at + 128)
        yield from visit(end, 0 if run == 0 else 2, (*prefix, (at, end, "bf16")))
    return set(visit(0, 0, ()))


def summaries(values, scale, group_width):
    means, intervals = {}, {}
    dimensions = len(values[0])
    center = tuple(round(Fraction(sum(row[j] for row in values), len(values))) for j in range(dimensions))
    for start in range(0, len(values), 128):
        stop = min(start + 256, len(values))
        packet = start, stop, "direct"
        data = values[start:stop]
        means[packet] = [Fraction(sum(row[j] for row in data), len(data)) for j in range(dimensions)]
        intervals[packet] = data
    anchor = max(means, key=lambda packet:
                 max(abs(x - c) for x, c in zip(means[packet], center, strict=True)))
    direction = tuple(round(x) - c for x, c in zip(means[anchor], center, strict=True))
    pivot = max(range(dimensions), key=lambda j: abs(direction[j]))
    coarse = set(intervals)
    refined = set()
    for lo in range(0, len(values), group_width):
        hi = min(len(values), lo + group_width)
        key = lo, hi, "direct"
        data = values[lo:hi]
        intervals[key] = data
        means[key] = [Fraction(sum(row[j] for row in data), len(data)) for j in range(dimensions)]
        refined.add(key)
    stats = {}
    for packet, data in intervals.items():
        local = means[packet]
        x = round(scale * (local[pivot] - center[pivot]) / direction[pivot]) if direction[pivot] else 0
        residual = [mean - c - Fraction(x * u, scale)
                    for mean, c, u in zip(local, center, direction, strict=True)]
        disp = max(sum((v - mean)**2 for v in column)
                   for column, mean in zip(zip(*data, strict=True), local, strict=True))
        stats[packet] = (max(abs(y) for row in data for y in row), disp, ceil(max(map(abs, local))),
                         ceil(max(abs(mean - c) for mean, c in zip(local, center, strict=True))),
                         ceil(max(map(abs, residual))), x)
    return (list(zip(center, direction, strict=True)),
            {key: stats[key] for key in coarse}, {key: stats[key] for key in refined})


def sqrt_ceil(square):
    lower = isqrt(square.numerator // square.denominator)
    return lower + (lower**2 != square)


def reduce_error(errors, metadata):
    amax, dispersion, mean, delta, residual, slope = metadata
    mass = sum(errors)
    average = Fraction(mass, len(errors))
    variance = sum((x - average)**2 for x in errors)
    radius = sqrt_ceil(variance * dispersion)
    return (sum(map(abs, errors)) * amax, radius, mass, mass * slope,
            abs(mass)*mean, abs(mass)*delta, abs(mass)*residual)


def exact_reductions(p, v, metadata, groups, width):
    result, refined, signed = {}, {}, {}
    for packet, description in metadata.items():
        lo, hi, _ = packet
        values = p[lo:hi]
        errors = [coded - raw for coded, raw in zip(e4(values), values, strict=True)]
        result[packet] = [reduce_error(errors, description)]
        refined[packet], boxes = [], []
        for start in range(lo, hi, width):
            stop = min(hi, start + width)
            part = errors[start-lo:stop-lo]
            refined[packet].append(reduce_error(part, groups[start, stop, "direct"]))
            span = summarize(v[start:stop], [list(range(stop-start))])
            lower, upper = enclosure(part, span, True)
            boxes.append([*upper, *(-v for v in lower)])
        signed[packet] = list(map(sum, zip(*boxes, strict=True)))
    return result, refined, signed


def numeric_bounds(path, reductions, points, vertices, scale):
    terms = [item for p in path if p[2] == "direct" for item in reductions[p]]
    radius, variance, mass, slope, separate, centered, anchored = (
        map(sum, zip(*terms, strict=True)) if terms else (0,) * 7
    )
    dot = lambda pair: abs(mass * pair[0] + Fraction(slope * pair[1], scale))
    support = max(map(dot, points))
    assert support == max(map(dot, vertices))
    return [radius, variance + separate,
            variance + centered + abs(mass) * max(abs(c) for c, _ in points),
            variance + anchored + ceil(support)]


def candidate_metrics(path, rows, labels, limits):
    for field in (1, 2):
        truth = []
        for row, limit in zip(rows, limits, strict=True):
            vector = [labels[packet][row][field] for packet in path]
            truth.append(max(map(sum, zip(*vector, strict=True))))
        yield truth


def common_finish(n, ticks, timing):
    trace = [(row, row == 0) for _ in range(n) for row in (0, 1)]
    graph = prepare_graph(trace, 2, ticks, timing)
    end, _ = completion(graph, "P" * len(trace) + "RR")
    assert end is not None
    return end


def check_case(record, inputs, original, timing, cfg, counts, examples):
    p, v, raw_p, raw_v, labels, points, metadata, groups = inputs
    k, rows, ticks = (record[key] for key in ("k", "pair", "ticks"))
    vertices = [tuple(x) for x in original[1]]
    assert set(vertices) <= set(points)
    assert record["pair"] == original[0]["pair"]
    sampled = record["paths"]
    limits = [sum(raw_p[row]) * max(abs(x) for y in raw_v for x in y) // k for row in rows]
    assert record["limits"] == limits
    base = original[0]["restricted"]
    demand = [a[2] for a in base["actions"] if a[0] == "P"]
    lhs, load, ret = (timing[name] for name in ("lhs_ticks", "panel_ticks", "return_ticks"))
    lower = max(lhs * len(demand) + load * len(set(demand)) + 2 * ret,
                lhs + load + ticks * len(demand) + ret)
    assert record["baselines"] == [lower, base["done"], original[0]["joint"]["done"]]
    reductions = [exact_reductions(p[row], v, metadata, groups, cfg["group_width"]) for row in rows]
    allowed = {mode: [] for mode in (*MODES, "signed", "grouped_signed", "exact")}
    seen = set()
    for path, observed in sampled:
        path = tuple(map(tuple, path))
        assert path not in seen
        seen.add(path)
        intervals, exact = candidate_metrics(path, rows, labels, limits)
        fine = []
        for actual, (coarse, refined, signed), literal in zip(exact, reductions, observed, strict=True):
            rebuilt = numeric_bounds(path, coarse, points, vertices, cfg["coefficient_scale"])
            grouped = numeric_bounds(path, refined, points, vertices, cfg["coefficient_scale"])
            assert literal == [*rebuilt, min(*rebuilt, *grouped)] and all(actual <= bound for bound in literal)
            vector = [signed[packet] for packet in path if packet[2] == "direct"]
            upper = max(map(sum, zip(*vector, strict=True)), default=0)
            assert actual <= upper
            fine.append(upper)
            counts["receiver_bound_checks"] += len(literal)
        if all(error <= limit for error, limit in zip(intervals, limits, strict=True)):
            allowed["signed"].append(path)
        if all(min(a,b) <= limit for a,b,limit in zip(intervals, fine, limits, strict=True)):
            allowed["grouped_signed"].append(path)
        if all(error <= limit for error, limit in zip(exact, limits, strict=True)):
            allowed["exact"].append(path)
        for i, mode in enumerate(MODES):
            if all(bounds[i] <= limit for bounds, limit in zip(observed, limits, strict=True)):
                allowed[mode].append(path)
        counts["candidate_pairs"] += 1
    assert seen == routes(len(v))
    for mode, paths in allowed.items():
        chosen = min(paths, key=lambda path: (len(path), path))
        time = common_finish(len(chosen), ticks, timing)
        delays = [delay for delay in cfg["observer_delays"] if time + delay < lower]
        counts[f"{mode}/eligible_path_counts"] += len(paths)
        for delay in delays:
            counts[f"{mode}/strict/{delay}"] += 1
        if mode in MODES:
            expected = record["certified"][mode]
            assert tuple(map(tuple, expected["path"])) == chosen
            assert expected["time"] == time and expected["delays"] == delays
        if delays:
            key = f"{mode}/{ticks}"
            previous = examples.get(key)
            gap = lower - time
            if previous is None or gap > previous["gap"]:
                examples[key] = dict(head=record["head"], k=k, pair=rows, time=time,
                                     path=chosen, baseline_bound=lower, oracle=record["baselines"][2], gap=gap)
    counts["cases"] += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    cfg, timing = (json.loads(path.read_bytes()) for path in (PROTOCOL, TIMING))
    result = json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))
    with ZipFile(ARCHIVE) as archive:
        previous = json.loads(gzip.decompress(archive.read("summary.json.gz")))["high_resolution"]
    key = lambda case: (tuple(case["head"]), case["k"], case["ticks"])
    source = {key(case): case for case in previous}
    expected = {tuple(case["head"]): case for case in result["summaries"]}
    numeric = {}
    counts, examples = Counter(), {}
    for head, raw_p, raw_v, ep, ev in heads(json.loads(CAPTURE.read_bytes())):
        head = tuple(head)
        if head not in expected:
            continue
        p, v = prepare(raw_p, raw_v, ep, ev)
        labels = compile_choices(p, v, 64)
        points, metadata, groups = summaries(v, cfg["coefficient_scale"], cfg["group_width"])
        numeric[head] = p, v, raw_p, raw_v, labels, points, metadata, groups
        item = expected[head]
        assert item["windows"] == len(metadata)
        assert item["groups"] == len(groups)
        counts["total_panel_profiles"] += len(metadata)
        counts["total_group_profiles"] += len(groups)
        counts["hull_vertices"] += len(item["hull"])
        counts["max_hull_vertices"] = max(counts["max_hull_vertices"], len(item["hull"]))
        counts["window_symbols_per_row"] += sum(b-a for a,b,_ in metadata)
        assert item["window_symbols"] == sum(b-a for a,b,_ in metadata)
    checked = set()
    for record in result["cases"]:
        case = key(record)
        assert case not in checked
        checked.add(case)
        head = tuple(record["head"])
        check_case(record, numeric[head], (source[case], expected[head]["hull"]), timing, cfg, counts, examples)
    assert checked == set(source)
    (target / "audit.json").write_text(json.dumps(dict(counts=counts, samples=examples), indent=2, sort_keys=True) + "\n")
    print(json.dumps(counts, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
