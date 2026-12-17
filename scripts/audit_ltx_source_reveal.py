"""Audit a late exact source consumer with an unchanged narrow work schedule."""

import argparse
from bisect import bisect_right
from collections import Counter
from functools import cache
import gzip
from hashlib import sha256
from itertools import accumulate, product
import json
from pathlib import Path
from zipfile import ZipFile

from audit_ltx_source_state import frozen_calendar, frozen_geometries, prefix_profile
from ltx_banked_lowering_schedule import LHS_BYTES, PATCH, ROOT, WORD_BYTES


PARENT = ROOT / "reports/statistics/2026-12-17-ltx-source-state"
SHAPES = {(128, 1), (256, 2), (512, 4), (1024, 8)}


def prefix_masks(scores):
    """Return all prefix indices with occupancy score at most a threshold."""
    levels, masks = [], [0]
    for score, index in sorted((score, index) for index, score in enumerate(scores)):
        levels.append(score)
        masks.append(masks[-1] | (1 << index))
    return levels, masks


def calendars(inputs, word_bytes, packet_bytes, selectors):
    scores, events, deadlines = prefix_profile(*inputs, word_bytes, packet_bytes)
    last_users = {word: index for index, words in enumerate(inputs[0]) for word in words}
    ranks = {frozenset(): prefix_masks(scores)}
    for raw in selectors:
        counts = Counter(last_users[word] for word in raw)
        held = accumulate((word_bytes * counts[index] for index in range(len(inputs[0]))), initial=0)
        pinned_scores = tuple(base + keep for base, keep in zip(scores, held, strict=True))
        ranks[raw] = prefix_masks(pinned_scores)
    return events, ranks, deadlines


def reserve_calendar(events, epochs):
    """Split only where the base calendar or the exact-reservation set changes."""
    starts = [event[0] for event in events]
    boundaries = sorted(set(starts) | {tick for tick, _ in epochs})
    stops = boundaries[1:] + [boundaries[-1] + 1]
    pins = dict(epochs)
    current = frozenset()
    result = []
    for begin, end in zip(boundaries, stops, strict=True):
        current = pins.get(begin, current)
        _, low, high, offset = events[bisect_right(starts, begin) - 1]
        mask = (1 << (high + 1)) - (1 << low)
        result.append((begin, end, mask, offset, current))
    return result


def possible(calendar, ranks, capacity, state, *, backward=False):
    intervals = reversed(calendar) if backward else calendar
    for begin, end, bounds, offset, pins in intervals:
        levels, masks = ranks[pins]
        permitted = bounds & masks[bisect_right(levels, capacity - offset)]
        for _ in range(end - begin):
            if backward:
                feasible = state & permitted
                updated = feasible | (feasible >> 1)
            else:
                updated = permitted & (state | (state << 1))
            if not updated or updated == state:
                break
            state = updated
        state = updated
        if not state:
            break
    return state


def capacity_search(feasible, lower, upper):
    assert feasible(upper)
    while lower < upper:
        middle = (lower + upper) // 2
        if feasible(middle):
            upper = middle
        else:
            lower = middle + 1
    return lower


def tail_states(events, ranks, releases):
    """Cache the common no-pin tail for all recovery boundaries of this schedule."""
    no_pins = frozenset()
    full = reserve_calendar(events, tuple((time, no_pins) for time in releases))
    bounds = [tick for tick, *_ in full]
    parts = [full[bisect_right(bounds, start) - 1:bisect_right(bounds, end - 1)]
             for start, end in zip(releases, (*releases[1:], full[-1][1]), strict=True)]
    final = 1 << (len(ranks[no_pins][0]) - 1)

    @cache
    def at_capacity(capacity):
        state = final
        states = {}
        for release, part in zip(reversed(releases), reversed(parts), strict=True):
            state = possible(part, ranks, capacity, state, backward=True)
            states[release] = state
        return states

    return at_capacity


def solve_case(events, ranks, subsets, reveal, release, upper, baseline=0, tails=None):
    assert 0 < reveal < release
    pool = frozenset().union(*subsets)
    no_pins = frozenset()
    if tails is None:
        tails = tail_states(events, ranks, (release,))
    full = [entry for entry in reserve_calendar(events, ((0, pool), (release, no_pins))) if entry[0] < release]
    shared = [entry for entry in reserve_calendar(events, ((0, pool), (reveal, no_pins))) if entry[0] < reveal]
    suffixes = [[entry for entry in reserve_calendar(events, ((reveal, part), (release, no_pins)))
                 if reveal <= entry[0] < release] for part in subsets]
    known = [[entry for entry in reserve_calendar(events, ((0, part), (release, no_pins))) if entry[0] < release]
             for part in subsets]

    @cache
    def causal(capacity):
        final = tails(capacity)[release]
        if not final:
            return False, False
        prefix = possible(shared, ranks, capacity, 1)
        if not prefix:
            return False, False
        predecessors = [possible(suffix, ranks, capacity, final, backward=True) for suffix in suffixes]
        independent = all(prefix & branch for branch in predecessors)
        for branch in predecessors:
            prefix &= branch
        return independent, bool(prefix)

    clairvoyant = [capacity_search(lambda cap: possible(branch, ranks, cap, 1) & tails(cap)[release], baseline, upper)
                   for branch in known]
    separately_prepared = capacity_search(lambda cap: causal(cap)[0], max(clairvoyant), upper)
    shared_capacity = capacity_search(lambda cap: causal(cap)[1], separately_prepared, upper)
    full_capacity = capacity_search(lambda cap: possible(full, ranks, cap, 1) & tails(cap)[release], shared_capacity, upper)
    return dict(known=clairvoyant, separate_with_union=separately_prepared, causal=shared_capacity, full=full_capacity)


def controls():
    cases = gaps = 0
    reads = {"a": 0, "b": 0, "c": 1}
    subsets = (frozenset(("a", "c")), frozenset(("b",)))
    for packets in ((("a", "b"), ("b", "c"), ("a", "c")), (("a",), ("b",), ("c",)),
                    (("a", "b", "c"), ("a",), ("a",))):
        for word_bytes, packet_bytes, slack, reuse in product((1, 3), (1, 4), (0, 1, 3), (0, 2)):
            accept = tuple(tick + slack + 1 for tick in range(1, 4))
            final = tuple(time + reuse * int(index % 2 == 0) for index, time in enumerate(accept))
            inputs = packets, reads, accept, final, 1
            events, ranks, deadlines = calendars(inputs, word_bytes, packet_bytes, (*subsets, frozenset(reads)))
            launch_times = [times for times in product(*(range(max(reads[word] for word in words), stop + 1)
                             for words, stop in zip(packets, deadlines, strict=True)))
                            if all(before < after for before, after in zip(times[:-1], times[1:], strict=True))]
            for reveal, hold in product((1, 2, 4), (1, 3)):
                release = reveal + hold
                branches = [{}, {}]
                all_cost, known = [], [[], []]
                for times in launch_times:
                    prefix = tuple(start for start in times if start < reveal)
                    for phase, part in enumerate(subsets):
                        for use_union in (False, True):
                            live_bytes = []
                            for tick in range(max(max(final), release) + 1):
                                raw_required = (set(reads) if use_union and tick < reveal else part) if tick < release else ()
                                raw_live = sum(reads[word] <= tick and (word in raw_required or any(
                                    start > tick and word in words for start, words in zip(times, packets, strict=True)))
                                               for word in reads)
                                prepared_live = sum(start <= tick < stop for start, stop in zip(times, final, strict=True))
                                live_bytes.append(word_bytes * raw_live + packet_bytes * prepared_live)
                            if use_union:
                                old = branches[phase].get(prefix, float("inf"))
                                branches[phase][prefix] = min(old, max(live_bytes))
                            else:
                                known[phase].append(max(live_bytes))
                    all_cost.append(max(word_bytes * sum(reads[word] <= tick and (tick < release or any(
                        start > tick and word in words for start, words in zip(times, packets, strict=True))) for word in reads)
                        + packet_bytes * sum(start <= tick < stop for start, stop in zip(times, final, strict=True))
                        for tick in range(max(max(final), release) + 1)))
                expected = dict(known=[min(values) for values in known],
                                separate_with_union=max(min(branch.values()) for branch in branches),
                                causal=min(max(left, branches[1][prefix]) for prefix, left in branches[0].items()),
                                full=min(all_cost))
                result = solve_case(events, ranks, subsets, reveal, release, 3 * (word_bytes + packet_bytes))
                assert result == expected
                gaps += int(result["causal"] > result["separate_with_union"])
                cases += 1
    return dict(cases=cases, causal_gaps=gaps)


def archived_state():
    manifest = json.loads((PARENT / "index.json").read_bytes())
    capsule = PARENT / "evidence.zip"
    identity, = [entry for entry in manifest["files"] if entry["archive"] == capsule.name]
    assert sha256(capsule.read_bytes()).hexdigest() == identity["sha256"]
    with ZipFile(capsule) as archive:
        return manifest["run"], json.loads(gzip.decompress(archive.read("report.json.gz")))


def experiment(selected_shape=None, selected_schedule=None):
    parent_run, reference = archived_state()
    records = {}
    for _, shape, operators, schedules in frozen_geometries():
        if shape not in SHAPES or (selected_shape is not None and shape != selected_shape):
            continue
        name = f"{shape[0]}/{shape[1]}"
        frozen = reference["records"][name]
        assert frozen["operators"] == operators
        profiles = {}
        for (mode, order), row in schedules.items():
            key = f"{mode}/{order}"
            if selected_schedule is not None and key != selected_schedule:
                continue
            inputs, _, metadata = frozen_calendar(*shape, mode, order, row)
            reads = inputs[1]
            baseline = frozen["profiles"][key]["exact"]
            assert all(frozen["profiles"][key][field] == value for field, value in metadata.items())
            upper = baseline + len(reads) * WORD_BYTES
            last_read = max(reads.values())
            windows = {}
            tails = None
            for dimension in ("left-right", "earlier-later"):
                axis, split = (1, PATCH[2] // 2) if dimension == "left-right" else (0, PATCH[0] * PATCH[1] // 2)
                subsets = (frozenset(word for word in reads if word[axis] < split),
                           frozenset(word for word in reads if word[axis] >= split))
                assert len(subsets[0]) == len(subsets[1]) and subsets[0].isdisjoint(subsets[1])
                events, ranks, _ = calendars(inputs, WORD_BYTES, LHS_BYTES, (*subsets, frozenset(reads)))
                if tails is None:
                    tails = tail_states(events, ranks, (last_read + 64, last_read + 256))
                for hold, notice in ((64, 64), (64, 1), (256, 256), (256, 1)):
                    release = last_read + hold
                    reveal = release - notice
                    result = solve_case(events, ranks, subsets, reveal, release, upper, baseline, tails=tails)
                    windows[f"{dimension}/{hold}/{notice}"] = dict(**result, reveal=reveal, recovery=release)
            profiles[key] = dict(baseline=baseline, full_raw_bytes=len(reads) * WORD_BYTES, windows=windows)
        records[name] = dict(operators=operators, profiles=profiles)
    return dict(parent_run=parent_run, controls=controls(), records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shape", choices=tuple(f"{c}/{p}" for c, p in sorted(SHAPES)))
    parser.add_argument("--schedule", choices=tuple(
        f"{mode}/{order}" for mode, order in product(("direct-im2col", "spatial-f2"), ("panel-major", "tile-major"))
    ))
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    shape = tuple(map(int, args.shape.split("/"))) if args.shape else None
    result = experiment(shape, args.schedule)
    payload = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f"Verified {result['controls']['cases']} branch policy calendars on {len(result['records'])} LTX geometries.")


if __name__ == "__main__":
    main()
