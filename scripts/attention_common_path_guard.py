"""Certify a common precision plan using compact receiver statistics."""

import argparse
from collections import defaultdict, namedtuple
from fractions import Fraction
import gzip
import json
from math import isqrt
from pathlib import Path
from zipfile import ZipFile

from attention_packet_operands import e4_encode, matched
from attention_value_certificate import PROTOCOL as CAPTURE, ROOT, heads, value_summary


PROTOCOL = ROOT / "data/attention-common-path-guard-20261216/protocol.json"
TIMING = ROOT / "data/attention-shared-staging-20261216/protocol.json"
ARCHIVE = ROOT / "reports/statistics/2026-12-16-attention-joint-packets/evidence.zip"
Profile = namedtuple("Profile", "amax spread mean centered_gap anchored_gap slope")
MODES = ("range", "moment", "center", "hull", "grouped")


def ceil_div(x, n):
    return -(-x // n)


def ceil_root(x):
    answer = isqrt(x)
    return answer + (answer * answer != x)


def hull(points):
    ordered = sorted(set(points))
    if len(ordered) <= 1:
        return ordered

    def half(sequence):
        edge = []
        for x, y in sequence:
            while len(edge) >= 2:
                ax, ay = edge[-2]
                bx, by = edge[-1]
                if (bx - ax) * (y - ay) > (by - ay) * (x - ax):
                    break
                edge.pop()
            edge.append((x, y))
        return edge[:-1]

    return half(ordered) + half(reversed(ordered))


def cover(n, width):
    baseline = tuple((start, min(n, start + width), "bf16") for start in range(0, n, width))
    yield baseline
    for start in range(0, n, width):
        for end in range(start, n, 2 * width):
            stop = min(end + 2 * width, n)
            before = tuple(op for op in baseline if op[1] <= start)
            middle = tuple((i, min(stop, i + 2 * width), "direct") for i in range(start, stop, 2 * width))
            after = tuple(op for op in baseline if op[0] >= stop)
            yield before + middle + after


def profile(v, width, scale, group_width):
    n = len(v)
    center = [round(Fraction(sum(column), n)) for column in zip(*v, strict=True)]
    spans = {}
    for start in range(0, n, width):
        stop = min(n, start + 2 * width)
        _, values = value_summary(v, list(range(start, stop)))
        length = stop - start
        sums = [x[2] for x in values]
        gap = max(abs(x - length*c) for x, c in zip(sums, center, strict=True))
        spans[start, stop, "direct"] = (length, sums, values, Fraction(gap, length))
    length, sums, _, _ = max(spans.values(), key=lambda span: span[-1])
    direction = [round(Fraction(x, length)) - c for x, c in zip(sums, center, strict=True)]
    groups = {}
    for start in range(0, n, group_width):
        stop = min(start + group_width, n)
        _, values = value_summary(v, list(range(start, stop)))
        length = stop - start
        sums = [x[2] for x in values]
        gap = max(abs(x - length*c) for x, c in zip(sums, center, strict=True))
        groups[start, stop, "direct"] = (length, sums, values, Fraction(gap, length))
    pivot = max(range(len(direction)), key=lambda j: abs(direction[j]))
    samples = {}
    for packet, (length, sums, values, gap) in (spans | groups).items():
        anchor = direction[pivot]
        numerator = scale * (sums[pivot] - length * center[pivot])
        slope = round(Fraction(numerator, length * anchor)) if anchor else 0
        residue = max(abs(scale * (x - length*c) - length*slope*u)
                      for x, c, u in zip(sums, center, direction, strict=True))
        samples[packet] = Profile(
            amax=max(max(-lo, hi) for lo, hi, _, _ in values),
            spread=max(value[3] for value in values),
            mean=ceil_div(max(map(abs, sums)), length),
            centered_gap=ceil_div(gap.numerator, gap.denominator),
            anchored_gap=ceil_div(residue, scale * length),
            slope=slope,
        )
    constants = max(map(abs, center)), hull(zip(center, direction, strict=True))
    return ((*constants, {key: samples[key] for key in spans}),
            (*constants, {key: samples[key] for key in groups}))


def reduce_error(error, item):
    signed = sum(error)
    spread = len(error) * sum(e * e for e in error) - signed * signed
    radius = ceil_div(ceil_root(spread * item.spread), len(error))
    return item, signed, radius, sum(map(abs, error))


def observations(p, summaries, group_stats, group_width):
    results, reduced = {}, {}
    for packet, item in summaries.items():
        start, stop, _ = packet
        values = p[start:stop]
        error = [x - y for x, y in zip(e4_encode(values), values, strict=True)]
        results[packet] = [reduce_error(error, item)]
        reduced[packet] = []
        for lo in range(start, stop, group_width):
            hi = min(lo + group_width, stop)
            reduced[packet].append(reduce_error(error[lo-start:hi-start], group_stats[lo, hi, "direct"]))
    return results, reduced


def error_bounds(path, stats, metadata, scale):
    max_center, vertices, _ = metadata
    mass, trend, range_limit, moment_radius, separate, centered, anchored = (0,) * 7
    for packet in path:
        if packet[2] == "bf16":
            continue
        for item, signed, radius, l1 in stats[packet]:
            mass += signed
            trend += signed * item.slope
            range_limit += l1 * item.amax
            moment_radius += radius
            separate += abs(signed) * item.mean
            centered += abs(signed) * item.centered_gap
            anchored += abs(signed) * item.anchored_gap
    support = max(abs(scale * mass * a + trend * u) for a, u in vertices)
    return [range_limit, moment_radius + separate,
            moment_radius + centered + abs(mass)*max_center,
            moment_radius + anchored + ceil_div(support, scale)]


def common_schedule(packets, ticks, timing):
    # Process both rows for each panel before loading the next panel.
    first, matrix, link = 0, -ticks, 0
    for i in range(2 * packets):
        link = max(link, matrix) + timing["lhs_ticks"] + (i % 2 == 0) * timing["panel_ticks"]
        matrix = max(link, matrix + ticks)
        if i == 2 * packets - 2:
            first = matrix + ticks
    link = max(link, first) + timing["return_ticks"]
    return max(link, matrix + ticks) + timing["return_ticks"]


def fallback_lower(case, timing):
    trace = case["restricted"]
    panels = {action[2] for action in trace["actions"] if action[0] == "P"}
    issues = sum(action[0] == "P" for action in trace["actions"])
    lhs, load, ret = (timing[name] for name in ("lhs_ticks", "panel_ticks", "return_ticks"))
    return max(issues * lhs + len(panels) * load + 2 * ret, lhs + load + issues * case["ticks"] + ret)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    cfg, timing = (json.loads(path.read_bytes()) for path in (PROTOCOL, TIMING))
    scale = cfg["coefficient_scale"]
    with ZipFile(ARCHIVE) as archive:
        cases = json.loads(gzip.decompress(archive.read("summary.json.gz")))["high_resolution"]
    by_head = defaultdict(list)
    for case in cases:
        by_head[tuple(case["head"])].append(case)
    records, summaries = [], []
    for head, raw_p, raw_v, ep, ev in heads(json.loads(CAPTURE.read_bytes())):
        cases = by_head.get(tuple(head))
        if not cases:
            continue
        p, v = matched(raw_p, raw_v, ep, ev)
        metadata, groups = profile(v, 128, scale, cfg["group_width"])
        stats = [observations(row, metadata[2], groups[2], cfg["group_width"]) for row in p]
        paths = list(cover(len(v), 128))
        summaries.append(dict(head=head, hull=metadata[1], windows=len(metadata[2]),
                              groups=len(groups[2]), window_symbols=sum(b-a for a,b,_ in metadata[2])))

        def all_bounds(path, row):
            coarse = error_bounds(path, stats[row][0], metadata, scale)
            refined = error_bounds(path, stats[row][1], groups, scale)
            return [*coarse, min(*coarse, *refined)]

        for case in cases:
            k, pair, ticks = (case[field] for field in ("k", "pair", "ticks"))
            amplitude = max(abs(x) for row in raw_v for x in row)
            limits = [sum(raw_p[row]) * amplitude // k for row in pair]
            paths_and_bounds = [[path, [all_bounds(path, row) for row in pair]]
                                for path in paths]
            floor = fallback_lower(case, timing)
            certified = {}
            for i, mode in enumerate(MODES):
                eligible = [path for path, bounds in paths_and_bounds
                            if all(a[i] <= b for a, b in zip(bounds, limits, strict=True))]
                best = min(eligible, key=lambda route: (len(route), route))
                time = common_schedule(len(best), ticks, timing)
                certified[mode] = dict(path=best, time=time,
                                       delays=[delay for delay in cfg["observer_delays"] if time + delay < floor])
            records.append(dict(head=head, k=k, pair=pair, ticks=ticks, baselines=[floor, case["restricted"]["done"],
                                                                              case["joint"]["done"]],
                                limits=limits, paths=paths_and_bounds, certified=certified))
    target.mkdir(parents=True, exist_ok=False)
    payload = dict(cases=records, summaries=summaries)
    (target / "summary.json.gz").write_bytes(gzip.compress(json.dumps(payload, sort_keys=True).encode(), mtime=0))
    print(f"Checked common-path guards for {len(records)} archived controls", flush=True)


if __name__ == "__main__":
    main()
