"""Compare source deadline selection with full LTX static pair calendars."""

import argparse
from bisect import bisect_right
from collections import deque
import gzip
from hashlib import sha256
import heapq
import json
from pathlib import Path

from ltx_spatial_pair_service import CHANNELS, DEPTH, N, PRIOR, REPORTS, RHS, STRIPES, TAPS, WIDTH, k_groups, layer


CONTROL = REPORTS / "2026-12-20-ltx-spatial-pair-service/result.json.gz"


def fixed_writes(pause):
    """Fix the producer cadence using the existing oldest-row backpressure."""
    write = []
    resident = deque()
    tick = 0
    tap_rows = STRIPES // TAPS
    for row in range(STRIPES):
        if row and row % tap_rows == 0:
            assert len(resident) >= pause
            for _ in range(pause):
                resident.popleft()
            tick += pause
        if resident and resident[0] == row - DEPTH:
            resident.popleft()
            tick += 1
        write.append(tick)
        resident.append(row)
        tick += 1
        assert len(resident) <= DEPTH
    return write


def deadlines(write, depth):
    """Unit stripe read windows on the slots unused by the producer."""
    slots = set(write)
    available = [t for t in range(write[-1] + 1 + STRIPES) if t not in slots]
    close = [write[i + depth] - 1 if i + depth < len(write) else available[-1]
             for i in range(len(write))]
    return available, close


def earliest_deadline(write, slots, close):
    """Exact unit-job feasibility on fixed slots, including source releases."""
    queue = []
    cursor = 0
    read = [None] * len(write)
    for tick in slots:
        while cursor < len(write) and write[cursor] < tick:
            heapq.heappush(queue, (close[cursor], cursor))
            cursor += 1
        if queue:
            deadline, row = heapq.heappop(queue)
            if deadline < tick:
                return None
            read[row] = tick
    return read if all(t is not None for t in read) else None


def first_group_load(write, slots, close, rows):
    """Report a compulsory stripe count when earliest group service cannot fit."""
    target = max(write[row] for row in rows) + 1
    # The last stripe's release is only a lower bound. Count how many
    # spare slots would be needed to read the entire group this early.
    end = max(target, slots[len(rows) - 1])
    tightened = close.copy()
    for row in rows:
        tightened[row] = min(tightened[row], end)
    for count, deadline in enumerate(sorted(tightened), 1):
        capacity = bisect_right(slots, deadline)
        if count > capacity:
            return dict(group_target=end + 1, interval_end=deadline + 1,
                        required=count, slots=capacity)
    return None


def source(pause):
    groups = k_groups()
    write = fixed_writes(pause)
    slots, close = deadlines(write, DEPTH)
    first_group_shortfall = first_group_load(write, slots, close, groups[0])
    releases = []
    for group in groups:
        lower = max(write[row] for row in group) + 1
        upper = max(close[row] for row in group)
        while lower < upper:
            target = (lower + upper) // 2
            test = close.copy()
            for row in group:
                test[row] = min(test[row], target)
            if earliest_deadline(write, slots, test) is None:
                lower = target + 1
            else:
                upper = target
        for row in group:
            close[row] = min(close[row], lower)
        releases.append(lower + 1)
    read = earliest_deadline(write, slots, close)
    assert read is not None
    assert [max(read[row] for row in group) + 1 for group in groups] == releases
    assert len(set(read)) == len(read) and set(read).isdisjoint(write)
    assert all(w < r < write[i + DEPTH] if i + DEPTH < len(write) else w < r
               for i, (w, r) in enumerate(zip(write, read, strict=True)))
    return dict(pause=pause, write=write, read=read, releases=releases,
                first_group_shortfall=first_group_shortfall, ring_bytes=DEPTH * WIDTH,
                write_finish=write[-1] + 1, copy_finish=max(write[-1], max(read)) + 1)


def measure(pair, control, candidate):
    first, second = pair["calls"]
    baseline = pair["baseline"]
    patches = first["modes"][0]["patches"]
    assert patches == second["modes"][0]["patches"]
    residual = first["output_scalars"] * 2
    planes, remainder = divmod(first["cold_rhs_bytes"], (CHANNELS // N) * len(k_groups()) * RHS)
    assert not remainder and planes > 0
    prices = (planes, control["transform_ticks"], control["inverse_ticks"], residual)
    rows = [layer(call, patches, baseline["mode"], baseline["cold"], *prices, schedule=candidate)
            for call in (first, second)]
    finish = rows[0]["finish"] + baseline["bridge"] + rows[1]["finish"] + baseline["join"]
    if candidate is None:
        assert rows == [baseline["first"], baseline["second"]]
        assert finish == baseline["finish"]
    return dict(finish=finish, widths=[row["widths"] for row in rows],
                minimum_arg=[row["minimum_arg"] for row in rows],
                first_k=[row["batches"][0]["first_k_ready"] for row in rows],
                peak_copy=[max(batch["copy_peak"] for batch in row["batches"]) for row in rows],
                order=[row["batches"][0]["order"] for row in rows])


def run(resolution):
    raw, prior = CONTROL.read_bytes(), PRIOR.read_bytes()
    archived = json.loads(gzip.decompress(raw))
    source_archive = json.loads(gzip.decompress(prior))
    record = next(row for row in source_archive["evidence"] if row["resolution"] == resolution)
    spatial = next(row for row in record["configurations"] if row["case"] == "spatial-sfc46")
    calls = spatial["calls"][1:3]
    rows_per_group = len(k_groups()[0])
    schedules = [source(pause) for pause in range(0, STRIPES // TAPS + 1, rows_per_group)]
    rank = min(schedules, key=lambda row: row["releases"])["pause"]
    first_only = min(schedules, key=lambda row: (row["releases"][0], row["pause"]))["pause"]
    results = []
    for cold in (True, False):
        baseline_rows = [row for row in archived["rows"] if row["cold"] == cold and row["resolution"] == resolution]
        controls = {row["mode"]: measure(dict(calls=calls, baseline=row), archived, None)
                    for row in baseline_rows}
        baseline = min(baseline_rows, key=lambda row: row["finish"])
        assert baseline["mode"] == "tap-paused"
        candidates = [dict(pause=s["pause"], **measure(dict(calls=calls, baseline=baseline), archived, s))
                      for s in schedules]
        print(resolution, cold, "baseline", baseline["finish"], "source choice", rank,
              [(row["pause"], row["first_k"][0], row["finish"]) for row in candidates], flush=True)
        results.append(dict(cold=cold, best_archived=baseline["mode"], controls=controls,
                            frozen_source_choice=rank, first_only=first_only, candidates=candidates))
    return dict(resolution=resolution, control_sha256=sha256(raw).hexdigest(),
                source_sha256=sha256(prior).hexdigest(), source=schedules, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", required=True, type=int, choices=(128, 256))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.resolution), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
