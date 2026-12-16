"""Schedule equal-length descriptor transfers in a protected raw-ingress calendar."""

import argparse
from bisect import bisect_left
from functools import lru_cache
import gzip
from itertools import product
import json
from pathlib import Path

from compact_observer_feeder import (
    CODE_BYTES, PATHS, RAW_BYTES, ROOT, TOKEN_BYTES, one_check, packets, peak, simulate,
)


PROTOCOL = ROOT / "data/compact-observer-idle-metadata-20261216/protocol.json"
POLICIES = ("early", "protected", "retimed")


def windows(raw_calendar, staging_slots, latency, idle):
    compressed = []
    for i, record in enumerate(raw_calendar):
        release = raw_calendar[i - staging_slots][1] if i >= staging_slots else 0
        deadline = record[1] - latency
        eligible = record[0] <= deadline
        compressed.append((bisect_left(idle, release), bisect_left(idle, deadline), eligible))
    return tuple(compressed)


def ordered_jobs(intervals, length):
    free = 0
    assignments = []
    for release, deadline, eligible in intervals:
        start = max(release, free)
        if eligible and start + length <= deadline:
            assignments.append(start)
            free = start + length
        else:
            assignments.append(None)
    return assignments


def optimum(intervals, length):
    """Independent dynamic program over all ordered subsets."""
    finish = [0]
    for release, deadline, eligible in intervals:
        if not eligible:
            continue
        before = finish[:]
        for count, previous in enumerate(before, 1):
            candidate = max(previous, release) + length
            if candidate <= deadline:
                if count == len(finish):
                    finish.append(candidate)
                else:
                    finish[count] = min(finish[count], candidate)
    return len(finish) - 1


@lru_cache(maxsize=256)
def protected_calendar(front_starts, raw_calendar, staging_slots, latency, meta_bytes):
    occupied = {tick for first, last in front_starts for tick in range(first, last)}
    idle = tuple(tick for tick in range(raw_calendar[-1][1] + 1) if tick not in occupied)
    intervals = windows(raw_calendar, staging_slots, latency, idle)
    assert all(r <= s and d <= e for (r, d, _), (s, e, _) in zip(intervals, intervals[1:]))
    length = (meta_bytes + TOKEN_BYTES - 1) // TOKEN_BYTES
    scheduled = ordered_jobs(intervals, length)
    transfers = tuple(idle[start:start + length] if start is not None else () for start in scheduled)
    assert sum(bool(tokens) for tokens in transfers) == optimum(intervals, length)
    seen = set()
    live = []
    for i, tokens in enumerate(transfers):
        if not tokens:
            continue
        release = raw_calendar[i - staging_slots][1] if i >= staging_slots else 0
        deadline = raw_calendar[i][1] - latency
        assert len(tokens) == length and min(tokens) >= release and max(tokens) < deadline
        assert not (set(tokens) & (seen | occupied))
        seen.update(tokens)
        live.append((tokens[0], raw_calendar[i][1], meta_bytes))
    state = peak(live)
    assert state <= staging_slots * meta_bytes
    return transfers, state, len(idle)


def replay(tiles, path, wide, transfers, metadata_state, raw_slots, latency, initiation, issue,
           result_budget, policy, observer_entry_bytes):
    winograd = path == "winograd"
    result_size = 512 * (20 if winograd else 4)
    result_slots = result_budget // result_size
    trace = wide["trace"]
    raw_epochs, output_epochs, observer_epochs, retire, records = [], [], [], [], []
    cursor = matrix = returns = vector = observer = raw_port = 0
    reserved = {tick for packet in transfers for tick in packet}
    narrow_count = probes = missed_probe = wasted_transfers = advanced = 0
    for tile, case in enumerate(tiles):
        tile_start = None
        result_gate = retire[-result_slots] if len(retire) >= result_slots else 0
        size = len(case["packets"][0][0])
        box, exact_error = [(0, 0)] * size, [0] * size
        for packet, (actual, proposed) in enumerate(case["packets"]):
            baseline = trace[cursor]
            assert baseline[:2] == (tile, packet)
            raw_start, raw_done, deadline = baseline[3], baseline[4], baseline[7]
            if policy == "retimed":
                # The original raw reservation is still a feasible
                # placement. Move left only as far as the live ownership
                # and the immutable metadata reservations permit.
                prior_release = records[cursor - raw_slots][8] if cursor >= raw_slots else 0
                start = max(baseline[2], raw_port, prior_release)
                duration = RAW_BYTES // TOKEN_BYTES
                while any(tick in reserved for tick in range(start, start + duration)):
                    start += 1
                assert start <= raw_start
                advanced += start < raw_start
                raw_start, raw_done = start, start + duration
                raw_port = raw_done
            tokens = transfers[cursor]
            ordinary = max(raw_done, matrix, result_gate)
            assert ordinary <= deadline
            limit = ordinary if policy == "early" else deadline
            end_observation = max(raw_done, observer, tokens[-1] + 1 if tokens else 0) + latency
            execute = ordinary
            narrow = False
            if tokens and end_observation <= limit:
                probes += 1
                observer = end_observation - latency + initiation
                observer_epochs.append((end_observation - latency, end_observation, observer_entry_bytes))
                execute = max(ordinary, end_observation)
                accepted, narrow = one_check(box, proposed, case["budget"])
                if narrow:
                    narrow_count += 1
                    box = accepted
                    exact_error = [a + b for a, b in zip(exact_error, actual, strict=True)]
            elif tokens:
                missed_probe += 1
            wasted_transfers += bool(tokens) and not narrow
            assert max(map(abs, exact_error)) <= case["budget"]
            duration = issue if narrow else 2 * issue
            matrix = execute + duration
            assert matrix <= baseline[9]
            if tile_start is None:
                tile_start = execute
            raw_epochs.append((raw_start, matrix, RAW_BYTES + CODE_BYTES))
            records.append((tile, packet, raw_start, raw_done, ordinary, deadline, end_observation,
                            execute, matrix, narrow))
            cursor += 1
        returns = max(returns, matrix) + (32 if winograd else 8)
        vector = max(vector, returns) + (16 if winograd else 4)
        retire.append(vector)
        output_epochs.append((tile_start, vector, result_size))
        assert vector <= wide["retire"][tile]
    assert cursor == len(trace)
    raw_peak = peak(raw_epochs)
    result_peak = peak(output_epochs)
    assert raw_peak <= raw_slots * (RAW_BYTES + CODE_BYTES) and result_peak <= result_budget
    return dict(last=retire[-1], first=retire[0], own_raw_peak=raw_peak,
                metadata_peak=metadata_state, result_peak=result_peak, narrowed=narrow_count,
                observer_peak=peak(observer_epochs),
                probes=probes, missed_probe=missed_probe, wasted_transfers=wasted_transfers,
                transferred=sum(bool(tokens) for tokens in transfers), advanced_raw=advanced,
                retire=retire, trace=records)


def controls():
    cases = 0
    for endpoints in product(range(4), repeat=6):
        pairs = tuple(zip(endpoints[:3], endpoints[3:], strict=True))
        if any(a > b or c > d for ((a, c), (b, d)) in zip(pairs, pairs[1:])):
            continue
        for valid in product((False, True), repeat=3):
            intervals = tuple((r, d, ok) for (r, d), ok in zip(pairs, valid, strict=True))
            for length in (1, 2, 3):
                result = ordered_jobs(intervals, length)
                assert sum(value is not None for value in result) == optimum(intervals, length)
                cases += 1
    return cases


def score(spec, feeder):
    cases, witnesses = [], {}
    audited = 0
    for identity, rows in packets(feeder):
        for path in PATHS:
            tiles = [modes[path] for _, modes in rows]
            for budget, issue in product(feeder["argument_budgets"], feeder["issue_service"]):
                result_budget = feeder["result_budget"]
                wide = simulate(tiles, path, budget, result_budget, issue, 0, "warm", 0, "wide")
                assert wide is not None
                for stages, size, latency, initiation in product(spec["prefetch_slots"], feeder["metadata_bytes"],
                                            feeder["observer_delays"], spec["observer_initiation"]):
                    entry_bytes = spec["observer_entry_bytes"]
                    observer_reserve = ((latency + initiation - 1) // initiation) * entry_bytes
                    capacity = (budget - stages * size - observer_reserve) // (RAW_BYTES + CODE_BYTES)
                    key = (identity, path, budget, issue, stages, size, latency, initiation)
                    if capacity <= 0:
                        cases.append(dict(setting=key, unavailable=True))
                        continue
                    protected = simulate(tiles, path, budget, result_budget, issue, 0, "warm", 0,
                                         "wide", capacity)
                    trace = protected["trace"]
                    raw = tuple((r[3], r[4]) for r in trace)
                    ready = tuple((r[4], r[7]) for r in trace)
                    transfers, state, idle_tokens = protected_calendar(raw, ready, stages, latency, size)
                    for policy in POLICIES:
                        result = replay(tiles, path, protected, transfers, state, capacity, latency,
                                        initiation, issue, result_budget, policy, entry_bytes)
                        audited += len(result["trace"])
                        assert result["observer_peak"] <= observer_reserve
                        assert result["own_raw_peak"] + stages * size + observer_reserve <= budget
                        raw_baseline = protected["last"]
                        summary = {k: v for k, v in result.items() if k not in ("trace", "retire")}
                        setting = (*key, policy)
                        cases.append(dict(setting=setting, wide=wide["last"], protected_wide=raw_baseline,
                                          idle_tokens=idle_tokens, packets=len(transfers),
                                          observer_reserved=observer_reserve, **summary))
                        name = f"{path}/{policy}"
                        improvement = raw_baseline - result["last"]
                        if name not in witnesses or improvement > witnesses[name]["difference"]:
                            witnesses[name] = dict(setting=setting, difference=improvement,
                                                   wide=wide, protected=protected, candidate=result,
                                                   transfers=transfers)
    return dict(cases=cases, witnesses=witnesses, audited_packet_events=audited,
                audited_calendars=protected_calendar.cache_info().misses, controls=controls())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    spec = json.loads(PROTOCOL.read_bytes())
    feeder = json.loads((ROOT / spec["feeder_protocol"]).read_bytes())
    report = score(spec, feeder)
    output.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(report, sort_keys=True, separators=(",", ":")).encode()
    (output / "cases.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(json.dumps(dict(cases=len(report["cases"]), audited=report["audited_packet_events"],
                          calendars=report["audited_calendars"], controls=report["controls"])), flush=True)


if __name__ == "__main__":
    main()
