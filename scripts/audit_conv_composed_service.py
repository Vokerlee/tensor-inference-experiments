"""Check the bank prefix bound, fixed-order service and finite state."""

import argparse
from collections import Counter, defaultdict
from functools import cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from audit_conv_bank_deadlines import max_in_suffix


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-composed-service-20261216/protocol.json"
MODES = ("direct", "winograd_external", "winograd_local")


def bank_prefix(condition, protocol):
    size, channels, layout, port = condition
    chunks = channels // protocol["values_per_word"]
    banks = protocol["bank_bundles"]
    tile_edges = tuple(range(0, size - 2, 2))
    tile_count = len(tile_edges)**2
    words = {}
    writes = [set() for _ in range(banks)]
    slots_per_pixel = (chunks + banks - 1) // banks
    for y, x, chunk in product(range(size), range(size), range(chunks)):
        covered = [i for i, (top, left) in enumerate(product(tile_edges, repeat=2))
                   if top <= y < top + 4 and left <= x < left + 4]
        offset = y + x if layout == "rotated" else 0
        bank = (offset + chunk) % banks
        write_slot = (y * size + x) * slots_per_pixel + chunk // banks
        writes[bank].add(write_slot)
        words[y, x, chunk] = (bank, write_slot + 1, min(covered), max(covered))
    if port == "1r1w":
        writes = [set() for _ in writes]
    ready = []
    for tile in range(tile_count):
        by_bank = [[] for _ in writes]
        for bank, release, first, _ in words.values():
            if first <= tile:
                by_bank[bank].append(release)
        completion = 0
        for releases, forbidden in zip(by_bank, writes, strict=True):
            slot = 0
            for release in sorted(releases):
                slot = max(slot, release)
                while slot in forbidden:
                    slot += 1
                slot += 1
            completion = max(completion, slot)
        ready.append(completion)
    return ready, words, writes


def components(condition, mode, protocol):
    _, channels, _, _, width, engine, transform, vector = condition
    warm_bytes = protocol["rhs_bytes_per_panel"]
    chunks = channels // protocol["values_per_word"]
    direct = mode == "direct"
    local = mode == "winograd_local"
    extent = 9 * channels if direct else channels
    k_panels = sum(1 for _ in range(0, extent, width))
    issue = k_panels * (4 if direct else 16)
    transforms = 0 if direct else len(range(0, 32 * chunks, transform))
    inverse = 0 if direct else len(range(0, 24, vector))
    durations = [issue + transforms, issue, engine * issue,
                 8 if direct else 32, inverse, 8 if local else 0, 4]
    resource = ["input", "shared", "matrix", "raw" if local else "shared",
                "inverse", "shared", "receiver"]
    return issue, durations, resource, warm_bytes * (k_panels if direct else issue)


def longest(timeline, ready, durations, resource):
    jobs = defaultdict(list)
    for tile in range(len(ready)):
        for phase, duration in enumerate(durations):
            if duration > 0:
                jobs[resource[phase]].append((tile, phase))
    pred = {}
    for queue in jobs.values():
        queue.sort(key=lambda pair: (pair[0] + pair[1], pair[1]))
        pred.update(zip(queue[1:], queue[:-1]))

    @cache
    def end(tile, phase):
        start = end(tile, phase - 1) if phase else ready[tile]
        if (tile, phase) in pred:
            start = max(start, end(*pred[tile, phase]))
        assert timeline[tile][phase] == [start, start + durations[phase]]
        return start + durations[phase]

    return [end(tile, len(durations) - 1) for tile in range(len(ready))]


def source_cache(row, words, writes, chosen_starts):
    reads = row["read_slots"]
    occupied = [set() for _ in writes]
    windows = [[] for _ in writes]
    intervals = []
    assert len(reads) == len(words)
    for (bank, release, first, last), slot in zip(
            (words[word] for word in sorted(words)), reads, strict=True):
        assert release <= slot < chosen_starts[first]
        assert slot not in writes[bank] and slot not in occupied[bank]
        occupied[bank].add(slot)
        windows[bank].append((release, chosen_starts[first] - 1))
        intervals.append((slot + 1, chosen_starts[last], 1))
    cuts = {0, chosen_starts[0], chosen_starts[-1], chosen_starts[len(chosen_starts) // 2]}
    for bank, slots in enumerate(occupied):
        for cut in cuts:
            assert sum(slot >= cut for slot in slots) == max_in_suffix(windows[bank], writes[bank], cut)
    return max_overlap(intervals)


def max_overlap(intervals):
    return max(sum(amount for start, end, amount in intervals if start <= t < end)
               for t in {start for start, _, _ in intervals})


def check_lifetimes(row, condition, issues, weights):
    records = defaultdict(list)
    mode = row["mode"]
    direct = mode == "direct"
    local = mode == "winograd_local"
    for visit in row["timeline"]:
        begin = [interval[0] for interval in visit]
        end = [interval[1] for interval in visit]
        records["argument"].extend([
            (begin[0], end[2], 256 * issues),
            (begin[0], end[0], (64 if direct else 128) * condition[1]),
        ])
        if direct:
            records["result"].append((begin[2], end[3], 2048))
            records["receiving"].append((begin[3], end[6], 2048))
        elif local:
            records["result"].extend([(begin[2], end[4], 8192),
                                       (begin[4], end[5], 2048)])
            records["receiving"].append((begin[5], end[6], 2048))
        else:
            records["result"].append((begin[2], end[3], 8192))
            records["receiving"].extend([(begin[3], end[4], 8192),
                                          (begin[4], end[6], 2048)])
    assert row["argument_bytes"] == max_overlap(records["argument"]) + weights
    assert row["result_bytes"] == max_overlap(records["result"])
    assert row["receiving_bytes"] == max_overlap(records["receiving"])


def verify(case, ready, words, writes, protocol):
    condition = case["condition"]
    assert ready == case["ready"]
    assert tuple(row["mode"] for row in case["paths"]) == MODES
    for row in case["paths"]:
        issues, duration, resource, weights = components(condition, row["mode"], protocol)
        assert row["issues_per_tile"] == issues
        assert row["resident_rhs_bytes"] == weights
        rows = row["timeline"]
        assert len(rows) == len(ready) and all(len(visit) == len(duration) for visit in rows)
        ends = longest(rows, ready, duration, resource)
        assert row["first"] == ends[0] and row["last"] == max(ends)
        assert row["source_words"] == source_cache(row, words, writes, [visit[0][0] for visit in rows])
        check_lifetimes(row, condition, issues, weights)
        fits = (row["argument_bytes"] <= protocol["argument_bytes"]
                and row["result_bytes"] <= protocol["result_bytes"])
        assert row["fits"] == fits


def require_rejection(case, altered, banks, protocol):
    case = dict(case, paths=[case["paths"][0] | altered, *case["paths"][1:]])
    try:
        verify(case, *banks, protocol)
    except AssertionError:
        return
    raise AssertionError(f"Corrupted case accepted: {tuple(altered)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    report = json.loads((args.directory / "schedule.json").read_bytes())
    assert report["protocol_sha256"] == sha256(raw).hexdigest()
    cases = report["cases"]
    fields = ("input_sizes", "channels", "layouts", "ports", "reduction_widths",
              "matrix_slots_per_issue", "preparation_adds_per_slot", "inverse_adds_per_slot")
    expected = set(product(*(protocol[key] for key in fields)))
    assert {tuple(case["condition"]) for case in cases} == expected
    assert len(cases) == len(expected)
    counters = Counter()
    banks = {}
    for case in cases:
        key = tuple(case["condition"][:4])
        if key not in banks:
            banks[key] = bank_prefix(key, protocol)
        verify(case, *banks[key], protocol)
        direct, external, local = case["paths"]
        if not all(row["fits"] for row in case["paths"]):
            counters["cases_with_capacity_rejection"] += 1
            for row in case["paths"]:
                if not row["fits"]:
                    counters["capacity/" + row["mode"]] += 1
            continue
        best = min(direct["last"], external["last"], local["last"])
        leaders = "/".join(row["mode"] for row in case["paths"] if row["last"] == best)
        counters["last/" + leaders] += 1
        if external["last"] > direct["last"] > local["last"]:
            counters["placement_reversal_external_loses"] += 1
        if local["last"] > direct["last"] > external["last"]:
            counters["placement_reversal_local_loses"] += 1
        if direct["issues_per_tile"] > external["issues_per_tile"] and direct["last"] < min(external["last"], local["last"]):
            counters["direct_wins_despite_more_issues"] += 1
        if direct["last"] < min(external["last"], local["last"]) and direct["first"] > min(external["first"], local["first"]):
            counters["direct_total_wins_first_loses"] += 1
        if direct["first"] < min(external["first"], local["first"]) and best < direct["last"]:
            counters["direct_first_wins_total_loses"] += 1
    first = cases[0]
    requirements = banks[tuple(first["condition"][:4])]
    row = first["paths"][0]
    require_rejection(first, {"last": row["last"] + 1}, requirements, protocol)
    require_rejection(first, {"argument_bytes": row["argument_bytes"] - 256}, requirements, protocol)
    require_rejection(first, {"read_slots": [0, *row["read_slots"][1:]]}, requirements, protocol)
    summary = dict(cases=len(cases), bank_scenarios=len(banks),
                   schedules=3 * len(cases), rejected_corruptions=3,
                   outcomes=dict(sorted(counters.items())))
    (args.directory / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
