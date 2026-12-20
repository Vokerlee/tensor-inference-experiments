"""Price window-aware overlap on a nonstallable LTX source burst."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import heapq
import json
from pathlib import Path

from ltx_bank_window_choice import CONTROL, measure
from ltx_spatial_pair_service import DEPTH, PRIOR, STRIPES, WIDTH, k_groups, source_schedule


def read_slots(overlap_count):
    # The independent half-width service reaches any four banks in the
    # first beat and the other four in the next beat. No word is visible
    # to the lowerer until both beats complete. A slot never straddles
    # the switch to full-width reads after the burst.
    return ([(2 * i + 1, 2 * i + 2) for i in range(overlap_count)]
            + [(tick, tick) for tick in range(STRIPES, 2 * STRIPES)])


def assign(slots, close):
    ready = []
    read = [None] * STRIPES
    row = 0
    for start, end in slots:
        while row < min(start, STRIPES):
            heapq.heappush(ready, (close[row], row))
            row += 1
        if ready:
            deadline, stripe = heapq.heappop(ready)
            if end > deadline:
                return None
            read[stripe] = end
    return read if all(tick is not None for tick in read) else None


def source_plan(read, slots, depth, groups):
    assert len(set(read)) == STRIPES
    start_by_end = {end: start for start, end in slots}
    port_load = Counter()
    for row, end in enumerate(read):
        start = start_by_end[end]
        assert row < start and (row + depth >= STRIPES or end < row + depth)
        if end < STRIPES:
            assert end == start + 1
            port_load[start] += 4
            port_load[end] += 4
        else:
            assert end == start
    assert max(port_load.values(), default=0) <= 4
    return dict(write_finish=STRIPES, copy_finish=max(read) + 1, read=read,
                ring_bytes=depth * WIDTH, concurrent_bank_ticks=sum(port_load.values()),
                releases=[max(read[i] for i in group) + 1 for group in groups])


def overlap_plans(overlap_count, groups):
    slots = read_slots(overlap_count)
    close = [row + DEPTH - 1 if row + DEPTH < STRIPES else slots[-1][1] for row in range(STRIPES)]
    control = assign(slots, close)
    if control is None:
        return None
    # Freeze the objective on the first downstream K operand. All
    # later stripes keep their exact overwrite deadlines. The unit
    # service order is checked independently by source_plan.
    low = max(groups[0]) + 1
    high = max(control[i] for i in groups[0])
    while low < high:
        trial = (low + high) // 2
        tightened = close.copy()
        for row in groups[0]:
            tightened[row] = min(tightened[row], trial)
        if assign(slots, tightened) is None:
            low = trial + 1
        else:
            high = trial
    for row in groups[0]:
        close[row] = min(close[row], low)
    early = assign(slots, close)
    assert early is not None and max(early[i] for i in groups[0]) == low
    return dict(overwrite_first=source_plan(control, slots, DEPTH, groups),
                first_k=source_plan(early, slots, DEPTH, groups))


def run(resolution):
    raw, prior = CONTROL.read_bytes(), PRIOR.read_bytes()
    archived = json.loads(gzip.decompress(raw))
    source_archive = json.loads(gzip.decompress(prior))
    record = next(row for row in source_archive["evidence"] if row["resolution"] == resolution)
    spatial = next(row for row in record["configurations"] if row["case"] == "spatial-sfc46")
    calls = spatial["calls"][1:3]
    assert all(c["modes"][0]["words_per_bank"] == STRIPES for c in calls)
    groups = k_groups()
    mandatory = STRIPES - DEPTH
    full = (STRIPES - 1) // 2
    assert overlap_plans(mandatory - 1, groups) is None
    plans = {"min_" + name: plan for name, plan in overlap_plans(mandatory, groups).items()}
    plans.update({"full_" + name: plan for name, plan in overlap_plans(full, groups).items()})
    striped = source_schedule("striped", groups)
    archived_overlap = source_plan(striped["read"], read_slots(full), DEPTH, groups)
    assert archived_overlap["copy_finish"] == striped["copy_finish"]
    deep = source_schedule("deep", groups)
    controls = []
    rows = []
    for cold in (True, False):
        comparators = {row["mode"]: row for row in archived["rows"]
                       if row["resolution"] == resolution and row["cold"] == cold}
        replays = {mode: measure(dict(calls=calls, baseline=row), archived, None)
                   for mode, row in comparators.items()}
        baseline = comparators["striped"]
        assert measure(dict(calls=calls, baseline=baseline), archived, deep) == replays["deep"]
        assert measure(dict(calls=calls, baseline=baseline), archived, archived_overlap) == replays["striped"]
        controls.append(dict(cold=cold, **replays))
        for mode, schedule in plans.items():
            row = measure(dict(calls=calls, baseline=baseline), archived, schedule)
            rows.append(dict(cold=cold, route=mode, **row))
    return dict(resolution=resolution, control_sha256=sha256(raw).hexdigest(),
                archived_source_sha256=sha256(prior).hexdigest(), source=plans, archived_overlap=archived_overlap,
                controls=controls, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", required=True, type=int, choices=(128, 256))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.resolution), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
