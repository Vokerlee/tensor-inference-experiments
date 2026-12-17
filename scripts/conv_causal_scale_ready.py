"""Replay irreversible scale decisions under a banked convolution calendar."""

import argparse
from collections import defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from bf16_common_lattice import grouped
from conv_bank_deadlines import bank_of, bounds, input_stream, latest, requests
from conv_budgeted_issues import LANES, blocks, weights
from conv_lattice_promotion import raw_integer, source_arrays
from conv_receiver_exponent_graph import FANS, WEIGHT_SHIFTS, direct_width_floor, weight_recode
from conv_relative_sign_ranges import OPERAND_SHIFT, PROTOCOL, add_projection, peak_header, spatial_energies
from conv_scale_window import project


BANKS = 8
WORD_LANES = 16
CHUNKS = LANES // WORD_LANES
WIDTH = 23
MANTISSA_CAP = (255 << (120 + 133))  # largest finite BF16 on the raw integer lattice
SIDEBAND_BYTES = 8
HINTS = ("none", "read_peak", "exponent", "exact_peak")
BYTES_PER_HINT = {"none": 0, "read_peak": 0, "exponent": 1, "exact_peak": 2}
PATHS = ("im2col", "winograd")
COMPONENTS = {"im2col": tuple(tuple(range(i, i + 9)) for i in range(0, 36, 9)),
              "winograd": (tuple(range(16)),)}


@lru_cache(maxsize=None)
def bank_schedule(path, layout, shared):
    packets = list(requests(4, CHUNKS, CHUNKS, path))
    first, _ = bounds(packets, 2)
    releases, occupied = input_stream(4, CHUNKS, BANKS, layout)
    jobs = [[] for _ in occupied]
    for word, deadline in first.items():
        jobs[bank_of(word, BANKS, layout)].append((deadline, releases[word], word))
    lo, hi = 0, max(releases.values()) + max(map(len, jobs))
    while lo < hi:
        mid = (lo + hi) // 2
        if latest(jobs, occupied, mid, shared) is None:
            lo = mid + 1
        else:
            hi = mid
    reads = latest(jobs, occupied, lo, shared)
    assert reads is not None and reads.keys() == releases.keys()
    for word, slot in reads.items():
        assert releases[word] <= slot < lo + first[word]
        assert not shared or slot not in occupied[bank_of(word, BANKS, layout)]
    reads = {word: slot + 1 for word, slot in reads.items()}
    ready = []
    startup = 0
    for words in packets:
        startup = max(startup, max(reads[word] for word in words))
        ready.append(startup + (4 if path == "winograd" else 0))
        startup += 1
    return packets, releases, ready, reads


def word_peaks(pixels):
    return {(y, x, group): max(abs(tile[4*y+x]) for tile in pixels[group*WORD_LANES:(group+1)*WORD_LANES])
            for y, x, group in product(range(4), range(4), range(CHUNKS))}


def hint_schedule(releases, reads, values, hint):
    if hint == "none":
        return {}, {}
    if hint == "read_peak":
        return {word: ready + 1 for word, ready in reads.items()}, {word: (v, v) for word, v in values.items()}
    rate = SIDEBAND_BYTES // BYTES_PER_HINT[hint]
    stamps, ranges = {}, {}
    slot = used = 0
    for word, ready in sorted(releases.items(), key=lambda item: (item[1], item[0])):
        if ready > slot or used == rate:
            slot, used = max(ready, slot + 1), 0
        stamps[word] = slot + 1
        used += 1
        value = values[word]
        if hint == "exact_peak" or not value:
            ranges[word] = value, value
        else:
            bits = value.bit_length()
            ranges[word] = 1 << (bits - 1), (1 << bits) - 1
    return stamps, ranges


def peak_interval(groups, intervals):
    lower = upper = 0
    for words in groups:
        pieces = [intervals[word] for word in words]
        bound = sum(hi for _, hi in pieces)
        upper = max(upper, bound)
        lower = max(lower, max(lo + hi - bound for lo, hi in pieces))
    return lower, upper


def matrix_packets(pairs, path, filters):
    packets = list(blocks(pairs, filters, 4, path))
    if path == "winograd":
        return packets, weight_recode(packets), WEIGHT_SHIFTS, FANS
    recoded = [(row, [[w // 4 for w in lane] for lane in kernels], mask)
               for row, kernels, mask in packets]
    assert all(w % 4 == 0 for _, kernels, _ in packets for lane in kernels for w in lane)
    return packets, recoded, (2,) * len(packets), COMPONENTS[path]


def reference_jobs(cover, components, latency):
    free = 0
    tasks = []
    for members in sorted(components, key=lambda group: max(cover[j] for j in group)):
        launch = max(free, max(cover[j] for j in members))
        free = launch + latency
        tasks.append((launch, free, members))
    return tasks


def observe(path, payload, hint, service, reserve=False):
    packets, releases, ready, reads, peaks, word_maxima, shifts, solve = payload
    hints, ranges = hint_schedule(releases, reads, word_maxima, hint)
    cover = [t + 1 for t in ready]
    inner = [[tuple(w for w in words if w[2] == k) for k in range(CHUNKS)] for words in packets]
    exact = [peak_header(v, 8) + w for v, w in zip(peaks, shifts, strict=True)]
    expected, _ = solve(tuple(exact))
    assert expected is not None
    reference = [0] * len(packets)
    jobs = reference_jobs(cover, COMPONENTS[path], service) if reserve else [
        (max(cover[j] for j in component), max(cover[j] for j in component) + service, component)
        for component in COMPONENTS[path]
    ]
    for _, finish, component in jobs:
        for j in component:
            reference[j] = finish

    # Each scan samples all evidence available at its start. Arrivals that
    # happen during service coalesce at the next start. Scans are triggered
    # by raw packet completions or the delivery of the full hint descriptor.
    agenda = sorted(set(cover) | ({max(hints.values())} if hints else set()))
    chosen = [None] * len(packets)
    scans = 0
    free = 0
    consumed = 0
    reserved = 0
    exact_jobs = 0
    while any(t is None for t in chosen):
        while reserve and reserved < len(jobs) and all(chosen[j] is not None for j in jobs[reserved][2]):
            reserved += 1
        next_scan = max(free, agenda[consumed]) if consumed < len(agenda) else None
        if reserve and reserved < len(jobs) and (next_scan is None or next_scan + service > jobs[reserved][0]):
            begin, finish, members = jobs[reserved]
            assert free <= begin and max(cover[j] for j in members) <= begin
            for j in members:
                if chosen[j] is None:
                    chosen[j] = finish
            free = finish
            reserved += 1
            exact_jobs += 1
            continue
        assert next_scan is not None
        start = next_scan
        while consumed < len(agenda) and agenda[consumed] <= start:
            consumed += 1
        available = {word: ranges[word] if hints and hints[word] <= start else (0, MANTISSA_CAP)
                     for word in releases}
        lower, upper = [], []
        for when, actual, groups, shift in zip(cover, peaks, inner, shifts, strict=True):
            lo, hi = (actual, actual) if when <= start else peak_interval(groups, available)
            assert lo <= actual <= hi
            lower.append(peak_header(lo, 8) + shift)
            upper.append(peak_header(hi, 8) + shift)
        low, _ = solve(tuple(lower))
        high, _ = solve(tuple(upper))
        assert low is not None and high is not None
        scans += 1
        free = start + service
        for j, (lo, answer, hi) in enumerate(zip(low, expected, high, strict=True)):
            assert lo <= answer <= hi
            if lo == hi and chosen[j] is None:
                chosen[j] = free
    if reserve:
        assert all(got <= deadline for got, deadline in zip(chosen, reference, strict=True))
    return dict(reference=reference, chosen=chosen, scans=scans, cover=cover, ready=ready,
                chosen_headers=[a - b for a, b in zip(expected, shifts, strict=True)],
                metadata_bytes=BYTES_PER_HINT[hint] * len(ranges), hint_last=max(hints.values(), default=0),
                included_reads=len(reads), exact_jobs=exact_jobs,
                hint_events=list(hints.values()))


def raw_events(packets, ready, reads, path):
    last = {word: time - (4 if path == "winograd" else 0)
            for words, time in zip(packets, ready, strict=True) for word in words}
    deltas = defaultdict(int)
    for word, time in reads.items():
        assert time <= last[word]
        deltas[time] += WORD_LANES * 2
        deltas[last[word]] -= WORD_LANES * 2
    return deltas


def peak_live(events):
    occupancy = peak = 0
    for time in sorted(events):
        occupancy += events[time]
        peak = max(peak, occupancy)
        assert occupancy >= 0
    assert occupancy == 0
    return peak


def issue_calendar(ready, scales, path, raw, hint_events=(), hint_bytes=0):
    events = defaultdict(int)
    converter = 0
    issue = -1
    issued = []
    for data, header in zip(ready, scales, strict=True):
        start = max(data, header, converter)
        converter = start + 1
        code = start + 2
        issue = max(issue + 1, code)
        issued.append(issue)
        wide_bytes = LANES * (4 if path == "winograd" else 2)
        events[data] += wide_bytes
        events[code] -= wide_bytes
        events[code] += LANES
        events[issue] -= LANES
    peak = peak_live(events)
    for time, change in raw.items():
        events[time] += change
    final_commit = max(scales)
    for time in hint_events:
        if time < final_commit:
            events[time] += hint_bytes
            events[final_commit] -= hint_bytes
    previous = -1
    output = []
    spatial_supports = FANS if path == "winograd" else COMPONENTS[path]
    reduction = 3 if path == "winograd" else 1
    for support in spatial_supports:
        release = max(issued[index] for index in support) + 1 + reduction
        previous = max(previous + 1, release)
        output.append(previous)
    return dict(first=issued[0], last=issued[-1], peak=peak, joint_peak=peak_live(events),
                first_output=output[0], last_output=output[-1])


def controls():
    checks = 0
    for intervals in product(((0, 1), (1, 2), (2, 2)), repeat=4):
        group = [tuple(range(4))]
        bounds = dict(enumerate(intervals))
        lo, hi = peak_interval(group, bounds)
        values = [tuple(x for x in range(-end, end + 1) if begin <= abs(x)) for begin, end in intervals]
        for x in product(*values):
            assert lo <= abs(sum(x)) <= hi
            checks += 1
    return checks


def run(spec):
    for archive in spec["archives"]:
        for key, raw in grouped(archive, spec):
            assert all(v & 65535 == 0 for pair in raw for v in pair)
            pairs = [(a >> 16, b >> 16) for a, b in raw]
            pixels = [[raw_integer(word) for word in tile] for tile in source_arrays(pairs)]
            maxima = word_peaks(pixels)
            filters = weights(LANES, 4, "signed")
            outcomes = []
            qualities = {}
            references = {}
            for path in PATHS:
                original, recoded, shifts, fans = matrix_packets(pairs, path, filters)
                peaks = [max(map(abs, row)) >> OPERAND_SHIFT for row, _, _ in original]
                l1 = tuple(zip(*([127 * sum(map(abs, lane)) for lane in kernel]
                                 for _, kernel, _ in recoded), strict=True))

                @lru_cache(maxsize=256)
                def solve(header):
                    return direct_width_floor(header, fans, l1, WIDTH)

                required = tuple(peak_header(v, 8) + w for v, w in zip(peaks, shifts, strict=True))
                physical, _ = solve(required)
                assert physical is not None
                exact_headers = [t - w for t, w in zip(physical, shifts, strict=True)]
                wide = [0] * 16
                for packet in original:
                    add_projection(wide, *packet)
                narrow = project(recoded, exact_headers, 8, path, shifts)["local"]
                references[path] = wide
                qualities[path] = spatial_energies(wide, [v - r for v, r in zip(narrow, wide, strict=True)])
                for layout, shared in product(("aligned", "rotated"), (False, True)):
                    packets, release, ready, reads = bank_schedule(path, layout, shared)
                    payload = packets, release, ready, reads, peaks, maxima, shifts, solve
                    raw = raw_events(packets, ready, reads, path)
                    raw_peak = peak_live(raw)
                    calendars = ((0, False), (2, False), (2, True), (4, True), (8, True))
                    for hint, (service, reserve) in product(HINTS, calendars):
                        observation = observe(path, payload, hint, service, reserve)
                        assert observation["chosen_headers"] == exact_headers
                        local_metadata = 2 if hint == "read_peak" else BYTES_PER_HINT[hint]
                        before = issue_calendar(ready, observation["reference"], path, raw)
                        after = issue_calendar(ready, observation["chosen"], path, raw,
                                               observation["hint_events"], local_metadata)
                        if reserve:
                            assert after["first"] <= before["first"] and after["last"] <= before["last"]
                            assert after["first_output"] <= before["first_output"]
                            assert after["last_output"] <= before["last_output"]
                        outcomes.append(dict(path=path, layout=layout, shared=shared, hint=hint, service=service,
                                             reserve=reserve, raw_peak=raw_peak, before=before, after=after, **observation))
            assert references["im2col"] == references["winograd"]
            yield dict(key=key, outcomes=outcomes, qualities=qualities)


def summarize(rows):
    result = {}
    dimensions = ("path", "layout", "shared", "hint", "service", "reserve")
    for row in rows:
        for case in row["outcomes"]:
            name = tuple(case[n] for n in dimensions)
            stats = result.setdefault(name, dict(cases=0, early=0, scans=0, first=0, earlier_last=0,
                                                  same_last=0, later_last=0, last_delta=0, peak_delta=0,
                                                  metadata=0, exact_jobs=0, all_ready_exact=0,
                                                  output_delta=0, earlier_output=0, joint_delta=0,
                                                  higher_joint=0, output_after=0))
            stats["cases"] += 1
            stats["early"] += sum(a < b for a, b in zip(case["chosen"], case["cover"], strict=True))
            stats["scans"] += case["scans"]
            last = case["before"]["last"] - case["after"]["last"]
            stats["first"] += case["after"]["first"] < case["before"]["first"]
            stats["earlier_last"] += last > 0
            stats["same_last"] += last == 0
            stats["later_last"] += last < 0
            stats["last_delta"] += last
            stats["peak_delta"] += case["before"]["peak"] - case["after"]["peak"]
            ready_delta = case["before"]["last_output"] - case["after"]["last_output"]
            stats["output_delta"] += ready_delta
            stats["earlier_output"] += ready_delta > 0
            stats["output_after"] += case["after"]["last_output"]
            joint_delta = case["before"]["joint_peak"] - case["after"]["joint_peak"]
            stats["joint_delta"] += joint_delta
            stats["higher_joint"] += joint_delta < 0
            stats["metadata"] += case["metadata_bytes"]
            stats["exact_jobs"] += case["exact_jobs"]
            stats["all_ready_exact"] += sum(a <= b for a, b in zip(case["chosen"], case["ready"], strict=True))
    return [{**dict(zip(dimensions, name, strict=True)), **stats}
            for name, stats in result.items()]


def quality_summary(rows):
    norms = {path: [[0, 0] for _ in range(3)] for path in PATHS}
    choices = {divisor: defaultdict(lambda: {"both": 0, "im2col_only": 0, "winograd_only": 0, "neither": 0,
                                              "im2col_first": 0, "winograd_first": 0, "tied": 0})
               for divisor in (16, 32, 64)}
    for row in rows:
        for path, metrics in row["qualities"].items():
            for aggregate, tally in zip(norms[path], metrics, strict=True):
                aggregate[0] += tally[0]
                aggregate[1] += tally[1]
        timed = defaultdict(dict)
        for case in row["outcomes"]:
            if case["reserve"]:
                timing_key = case["hint"], case["service"], case["layout"], case["shared"]
                timed[timing_key][case["path"]] = case["after"]["last_output"]
        for divisor, summaries in choices.items():
            admissible = [path for path, (_, _, (reference, error)) in row["qualities"].items()
                          if error * divisor**2 <= reference]
            for (hint, service, layout, shared), finishes in timed.items():
                tally = summaries[(hint, service)]
                if len(admissible) == 2:
                    tally["both"] += 1
                    a, b = finishes["im2col"], finishes["winograd"]
                    tally["im2col_first" if a < b else "winograd_first" if b < a else "tied"] += 1
                elif admissible:
                    tally[admissible[0] + "_only"] += 1
                else:
                    tally["neither"] += 1
    result = [dict(divisor=divisor, hint=hint, service=service, **counts)
              for divisor, options in choices.items() for (hint, service), counts in options.items()]
    return dict(pooled_energy=norms, admissible_pairs=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    checks = controls()
    rows = list(run(json.loads(protocol)))
    record = dict(protocol_sha256=sha256(protocol).hexdigest(), checked_intervals=checks,
                  rows=rows, summary=summarize(rows), quality=quality_summary(rows))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "causal-scale-ready.json.gz").write_bytes(
        gzip.compress(json.dumps(record, separators=(",", ":")).encode(), mtime=0))
    print(checks, len(rows), sum(len(r["outcomes"]) for r in rows), flush=True)


if __name__ == "__main__":
    main()
