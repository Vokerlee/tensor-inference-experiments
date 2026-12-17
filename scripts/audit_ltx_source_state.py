"""Minimize a shared raw and prepared source pool at fixed acceptance times."""

import argparse
from bisect import bisect_right
from collections import Counter
import gzip
from hashlib import sha256
from itertools import accumulate, product
import json
from pathlib import Path
from zipfile import ZipFile

from conv_bank_deadlines import bounds, latest
from ltx_banked_lowering_schedule import (
    BANKS, LHS_BYTES, MODES, RESULT_BYTES, ROOT, WORD_BYTES, WORD_VALUES, feed, load, matrix_requests,
    packet_groups, source, windows,
)


PARENT = ROOT / "reports/statistics/2026-12-17-ltx-banked-lowering-schedule"


def prefix_profile(packet_words, reads, first_accept, last_accept, latency, word_bytes, packet_bytes):
    """Build raw arrivals, prefix obligations and net storage for a fixed preparation order."""
    count = len(packet_words)
    last_user = {}
    earliest = []
    for index, words in enumerate(packet_words):
        earliest.append(max(reads[word] for word in words))
        for word in words:
            last_user[word] = index
    assert last_user.keys() == reads.keys()

    retired_raw = Counter(last_user.values())
    scores = tuple(accumulate((packet_bytes - word_bytes * retired_raw[index] for index in range(count)),
                               initial=0))
    incoming = Counter(reads.values())
    retired_prepared = Counter(last_accept)
    ready_prefix = tuple(accumulate(earliest, max))
    deadlines = tuple(first - latency for first in first_accept)
    need_prefix = tuple(reversed(tuple(accumulate(reversed(deadlines), min))))
    assert all(lo <= hi for lo, hi in zip(ready_prefix, need_prefix, strict=True))

    events = []
    offset = 0
    for tick in sorted(incoming.keys() | retired_prepared.keys() | set(ready_prefix) | set(need_prefix) | {0}):
        offset += word_bytes * incoming[tick] - packet_bytes * retired_prepared[tick]
        required = bisect_right(need_prefix, tick)
        eligible = bisect_right(ready_prefix, tick)
        events.append((tick, required, eligible, offset))
    assert events[-1][1] == count
    return scores, events, deadlines


def best_capacity(scores, events, upper):
    """Return exact capacities with unlimited or single-packet-per-tick preparation."""
    sorted_scores = sorted((score, index) for index, score in enumerate(scores))
    levels, masks = [], [0]
    for score, index in sorted_scores:
        levels.append(score)
        masks.append(masks[-1] | (1 << index))
    tick_stops = [tick for tick, *_ in events[1:]] + [events[-1][0] + 1]

    def feasible(capacity, serial):
        reachable = 1
        for (start, required, eligible, offset), stop in zip(events, tick_stops, strict=True):
            permitted = ((1 << (eligible + 1)) - (1 << required)) & masks[bisect_right(levels, capacity - offset)]
            if not serial:
                if permitted == 0:
                    return False
                continue
            for _ in range(stop - start):
                advanced = permitted & (reachable | (reachable << 1))
                if advanced == 0:
                    return False
                if advanced == reachable:
                    break
                reachable = advanced
        return True

    def invert(lower, serial):
        high = upper
        assert feasible(high, serial)
        while lower < high:
            middle = (lower + high) // 2
            if feasible(middle, serial):
                high = middle
            else:
                lower = middle + 1
        return lower

    ideal = invert(0, False)
    return ideal, invert(ideal, True)


def peak_for_times(scores, events, times):
    assert all(before < after for before, after in zip(times[:-1], times[1:], strict=True))
    peak = 0
    intervals = [tick for tick, *_ in events]
    for tick in sorted(set(intervals) | set(times)):
        _, required, eligible, offset = events[bisect_right(intervals, tick) - 1]
        prefix = bisect_right(times, tick)
        assert required <= prefix <= eligible
        peak = max(peak, scores[prefix] + offset)
    return peak


def latest_times(deadlines):
    times = []
    next_start = max(deadlines) + 1
    for deadline in reversed(deadlines):
        next_start = min(deadline, next_start - 1)
        times.append(next_start)
    return tuple(reversed(times))


def controls():
    cases = 0
    reads = {"a": 0, "b": 1, "c": 2}
    for packets in ((("a", "b"), ("b", "c"), ("a", "c")), (("a",), ("b",), ("c",)),
                    (("a", "b", "c"), ("a",), ("a",))):
        for word_bytes, packet_bytes, slack, reuse in product((1, 3), (1, 4), (0, 1, 3), (0, 2)):
            base = [max(reads[word] for word in words) for words in packets]
            for index in range(1, len(base)):
                base[index] = max(base[index], base[index - 1] + 1)
            accept = [start + slack + 1 for start in base]
            final = [first + reuse * int(index % 2 == 0) for index, first in enumerate(accept)]
            scores, calendar, deadline = prefix_profile(packets, reads, accept, final, 1, word_bytes, packet_bytes)
            ideal = optimal = float("inf")
            for times in product(*(range(max(reads[word] for word in words), stop + 1)
                                   for words, stop in zip(packets, deadline, strict=True))):
                if list(times) != sorted(times):
                    continue
                last_raw = {word: max(start for start, words in zip(times, packets, strict=True) if word in words)
                            for word in reads}
                usage = [word_bytes * sum(reads[word] <= tick < last_raw[word] for word in reads)
                         + packet_bytes * sum(start <= tick < stop for start, stop in zip(times, final, strict=True))
                         for tick in range(max(final) + 1)]
                cost = max(usage)
                ideal = min(ideal, cost)
                if len(set(times)) == len(times):
                    optimal = min(optimal, cost)
            result = best_capacity(scores, calendar, peak_for_times(scores, calendar, tuple(base)))
            assert result == (ideal, optimal)
            cases += 1
    return cases


def frozen_calendar(channels, panels, mode, order, archived):
    key = mode, "aligned", "split", 1, 1
    groups, feeder = feed(mode, channels, key[1], False, 1, 1)
    assert json.loads(json.dumps(feeder)) == archived["feed"]
    packet_words = tuple(words for group in groups for _, words in group)
    first, _ = bounds(packet_words, 1)
    birth, overwrite, _ = source(channels // WORD_VALUES, key[1], 1)
    begin = feeder["first_prepare"]
    assigned = latest(windows(birth, overwrite, first, begin, key[1]), [set() for _ in range(BANKS)], 0, False)
    reads = {word: slot + 1 for word, slot in assigned.items()}
    assert len(reads) * WORD_BYTES == feeder["raw_read_bytes"]

    batches, misses, reserve, _, packets = matrix_requests(key, channels, panels, order)
    assert packets == len(packet_words)
    frozen = archived["credit_series"][f"{order}/1/4/local"][str(RESULT_BYTES)]
    credits = RESULT_BYTES // frozen["result_record"]
    latency = 2 if mode == MODES[0] else 6
    first_accept, last_accept, deliveries = {}, {}, {}
    completions = []
    matrix = inverse = link = 0
    for count, batch in batches:
        assert count <= credits
        previous = len(completions) + count - credits
        if previous > 0:
            matrix = max(matrix, completions[previous - 1])
        for prepared, miss, tile in batch:
            packet = prepared - begin - latency
            matrix = max(matrix, prepared)
            first_accept.setdefault(packet, matrix)
            last_accept[packet] = matrix
            matrix += 1 + 9 * miss
            if tile is not None:
                inverse = max(inverse, matrix) + (0 if mode == MODES[0] else 6)
                link = max(link, inverse) + 16
                deliveries[tile] = link
                completions.append(link)
    assert frozen["rhs_loads"] == misses and frozen["operand_reserved"] == reserve
    assert frozen["spatial_group_ready"] == [deliveries[index] for index in range(len(groups))]
    assert frozen["last_spatial_group"] == link
    first_uses = tuple(first_accept[index] for index in range(packets))
    last_uses = tuple(last_accept[index] for index in range(packets))
    inputs = packet_words, reads, first_uses, last_uses, latency
    metadata = dict(packets=packets, raw_read_bytes=feeder["raw_read_bytes"], frozen_end=link,
                    first_accept=min(first_uses), last_accept=max(last_uses), reserve=reserve,
                    raw_peak_parent=feeder["raw_copy_peak"])
    return inputs, begin, metadata


def collect_calendar(channels, panels, mode, order, archived):
    inputs, begin, metadata = frozen_calendar(channels, panels, mode, order, archived)
    scores, calendar, deadlines = prefix_profile(*inputs, WORD_BYTES, LHS_BYTES)
    baseline = peak_for_times(scores, calendar, tuple(range(begin, begin + metadata["packets"])))
    just_in_time = peak_for_times(scores, calendar, latest_times(deadlines))
    ideal, exact = best_capacity(scores, calendar, min(baseline, just_in_time))
    return dict(**metadata, early=baseline, latest=just_in_time, ideal=ideal, exact=exact)


def frozen_geometries():
    ledger, _, _ = load()
    manifest = json.loads((PARENT / "index.json").read_bytes())
    path = PARENT / "evidence.zip"
    identity, = [entry for entry in manifest["files"] if entry["archive"] == path.name]
    assert sha256(path.read_bytes()).hexdigest() == identity["sha256"]
    with ZipFile(path) as archive:
        parent = json.loads(gzip.decompress(archive.read("report.json.gz")))
    archived = {(row["operator"], row["mode"]): row for row in parent["schedules"]
                if (row["layout"], row["ports"], row["write_gap"], row["prep_pitch"]) == ("aligned", "split", 1, 1)}
    by_shape = {}
    for row in ledger["operators"]:
        shape = row["channels"], -(-row["outputs"] // 128)
        by_shape.setdefault(shape, []).append(row["operator"])
    for shape, operators in sorted(by_shape.items()):
        profiles = {}
        for mode, order in product(MODES, ("panel-major", "tile-major")):
            frozen = archived[operators[0], mode]
            for operator in operators[1:]:
                row = archived[operator, mode]
                assert {k: v for k, v in frozen.items() if k != "operator"} == {
                    k: v for k, v in row.items() if k != "operator"}
            profiles[mode, order] = frozen
        yield manifest["run"], shape, operators, profiles
        feed.cache_clear()
        matrix_requests.cache_clear()
        packet_groups.cache_clear()


def experiment():
    records = {}
    for parent_run, shape, operators, schedules in frozen_geometries():
        profiles = {f"{mode}/{order}": collect_calendar(*shape, mode, order, frozen)
                    for (mode, order), frozen in schedules.items()}
        records[f"{shape[0]}/{shape[1]}"] = dict(operators=operators, profiles=profiles)
    return dict(controls=controls(), records=records, parent_run=parent_run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    result = experiment()
    payload = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f"Verified {result['controls']} literal calendars on {len(result['records'])} LTX geometries.")


if __name__ == "__main__":
    main()
