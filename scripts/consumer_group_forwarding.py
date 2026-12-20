"""Price source-write bypass into grouped operands under continuous LTX ingress."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import heapq
import json
from pathlib import Path

from ltx_direct_ring_capture import CONTROL, PRIOR
from ltx_nonstallable_ingress import CAP
from ltx_spatial_pair_service import ARENA, CHANNELS, LHS, N, RHS, STRIPES, WIDTH, div_up, k_groups, layer
from wan_subframe_last_read import CHUNK, INPUT_PORT, PARTS, Scenario, arrivals
from wan_window_reader_calendar import FRAMES, graph


WAN = CONTROL.parent.parent / "2026-12-20-wan-port-readiness" / "result.json.gz"
PACED = CONTROL.parent.parent / "2026-12-20-ltx-nonstallable-ingress"
MODES = ("copy", "lease", "free-capture")


def maximum_bytes(events):
    live = peak = 0
    peak_tick = 0
    for tick in sorted(events):
        live += events[tick]
        assert live >= 0
        if live > peak:
            peak, peak_tick = live, tick
    assert not live
    return peak, peak_tick


def slot_count(intervals):
    # Assign whole operand slots and check all declared writes and reads
    # are inside a slot lifetime. Expired slots can be assigned again.
    active = []
    spare = []
    slots = 0
    for start, end in sorted(intervals):
        while active and active[0][0] <= start:
            _, slot = heapq.heappop(active)
            heapq.heappush(spare, slot)
        if spare:
            slot = heapq.heappop(spare)
        else:
            slot = slots
            slots += 1
        assert end > start and slot not in {slot for _, slot in active}
        heapq.heappush(active, (end, slot))
    return slots


def group_input(patches, positions, transform_ticks, planes, *, mode):
    assert sorted(row for group in positions for row in group) == list(range(STRIPES))
    group_slots = []
    reading = []
    events = Counter()
    available = []
    ready = 0
    holding = max(map(len, positions)) * WIDTH if mode == "copy" else 0
    for patch in range(patches):
        groups = []
        for rows in positions:
            stripes = [patch * STRIPES + row for row in rows]
            start = max(ready, stripes[-1] + 1)
            captured = start + (len(rows) if mode != "free-capture" else 0)
            ready = captured + transform_ticks + div_up(planes * LHS, WIDTH)
            release = ready if mode == "lease" else captured
            assert stripes[0] < stripes[-1] < start <= captured <= release <= ready
            if mode == "free-capture":
                events.update({row: WIDTH for row in stripes})
                events[release] -= len(stripes) * WIDTH
            else:
                reading.append((start, captured))
                group_slots.append((stripes[0], release))
            groups.append(ready)
        available.append(groups)
    assert all(prev[1] <= curr[0] for prev, curr in zip(reading, reading[1:]))
    if mode == "free-capture":
        store, peak_tick = maximum_bytes(events)
        at_end = sum(value for tick, value in events.items() if tick < patches * STRIPES)
        slots = None
    else:
        slots = slot_count(group_slots)
        store = slots * max(map(len, positions)) * WIDTH
        for start, release in group_slots:
            events[start] += max(map(len, positions)) * WIDTH
            events[release] -= max(map(len, positions)) * WIDTH
        computed_peak, peak_tick = maximum_bytes(events)
        assert store == computed_peak
        at_end = sum(value for tick, value in events.items() if tick < patches * STRIPES)
    return available, holding, store, ready, dict(
        group_slots=slots, group_bytes_at_burst_end=at_end, group_peak_tick=peak_tick,
        source_write_bytes=patches * STRIPES * WIDTH,
        group_read_bytes=patches * STRIPES * WIDTH if mode != "free-capture" else 0,
    )


def compare(calls, count, baseline, prices, *, mode, cap):
    def forward(patches, groups, transform_ticks, planes):
        return group_input(patches, groups, transform_ticks, planes, mode=mode)

    rows = [layer(call, count, mode, True, *prices, argument_limit=cap, direct_capture=forward) for call in calls]
    if any(row is None for row in rows):
        return None
    first, second = rows
    bridge = first["finish"] + baseline["bridge"]
    return dict(first=bridge, final=bridge + second["finish"] + baseline["join"],
                min_bytes=max(row["minimum_arg"] for row in rows),
                reserved_bytes=max(b["arg_reserved"] for row in rows for b in row["batches"]),
                widths=[r["widths"] for r in rows],
                stages=[[{k: b[k] for k in ("raw_ring", "group_slots", "copy_peak", "first_k_ready",
                                            "last_k_ready", "group_bytes_at_burst_end", "group_peak_tick",
                                            "source_write_bytes", "group_read_bytes")}
                         for b in row["batches"]] for row in rows])


def ltx(resolution):
    archived = json.loads(gzip.decompress(CONTROL.read_bytes()))
    evidence = json.loads(gzip.decompress(PRIOR.read_bytes()))
    case = next(row for row in evidence["evidence"] if row["resolution"] == resolution)
    spatial = next(row for row in case["configurations"] if row["case"] == "spatial-sfc46")
    first, second = spatial["calls"][1:3]
    assert first["layer"].endswith(".0.conv1.conv") and second["layer"].endswith(".0.conv2.conv")
    count = first["modes"][0]["patches"]
    assert count == second["modes"][0]["patches"]
    shape = k_groups()
    planes, rest = divmod(first["cold_rhs_bytes"], (CHANNELS // N) * len(shape) * RHS)
    assert not rest
    transform = archived["transform_ticks"]
    prices = (planes, transform, archived["inverse_ticks"], first["output_scalars"] * 2)
    baseline = next(row for row in archived["rows"] if row["resolution"] == resolution and row["cold"]
                    and row["mode"] == "tap-paused")
    raw = (PACED / f"result-{resolution}.json").read_bytes()
    paced = json.loads(raw)
    widths = {}
    for n in range(1, count + 1):
        widths[n] = {}
        for mode in MODES:
            _, holding, group_store, _, detail = group_input(n, shape, transform, planes, mode=mode)
            encoded = n * len(shape) * planes * LHS
            widths[n][mode] = dict(group_store=group_store, preparer=holding, encoded=encoded,
                                   total=group_store + holding + encoded + WIDTH + 2 * RHS, **detail)
    witnesses = {}
    for cap in (CAP, ARENA):
        copies = paced["profiles"][f"1/{cap}"]
        pair = min(((value["final"], value["first"], key) for key, value in copies.items()
                    if value and not key.startswith("direct-")), default=None)
        trials = {mode: compare((first, second), count, baseline, prices, mode=mode, cap=cap) for mode in MODES}
        witnesses[cap] = dict(copy_control=pair, trials=trials)
        print(cap, pair, {k: (v["first"], v["final"]) if v else None for k, v in trials.items()}, flush=True)
    return dict(status="complete", resolution=resolution, input_sha256=sha256(raw).hexdigest(),
                full_cap_deadlines=paced["target"], widths=widths, cases=witnesses)


def wan():
    raw = WAN.read_bytes()
    original = json.loads(gzip.decompress(raw))
    result = {}
    for route in ("direct", "winograd"):
        jobs = graph(route, atomic=False)
        readers = [[j for j, job in enumerate(jobs) if frame in job.frames] for frame in range(FRAMES)]
        assert all(readers)
        route_summary = dict(
            reader_counts=[len(ids) for ids in readers],
            eligible_portions=sum(len(ids) == 1 for ids in readers) * PARTS,
            portions=FRAMES * PARTS, profiles={},
        )
        for separation in (48, 128):
            record = next(c for c in original["cases"] if c["route"] == route and c["split"] and c["shared"]
                          and c["scenario"]["separation"] == separation)
            intake = arrivals(Scenario(**record["scenario"]))
            events = Counter()
            waits = []
            for frame, ids in enumerate(readers):
                if len(ids) != 1:
                    continue
                job = jobs[ids[0]]
                for part in range(PARTS):
                    arrive = intake[frame * PARTS + part]
                    with_partners = max(intake[peer * PARTS + part] for peer in job.frames)
                    if with_partners > arrive:
                        events[arrive] += CHUNK
                        events[with_partners] -= CHUNK
                    waits.append(dict(frame=frame, part=part, earliest_sink=job.name,
                                      partner_lag=with_partners - arrive,
                                      own_completion=arrive + CHUNK // INPUT_PORT))
            peak, _ = maximum_bytes(events)
            route_summary["profiles"][separation] = dict(
                waiting_bytes_for_partners_only=peak, eligible_waits=waits,
            )
        result[route] = route_summary
    return dict(status="complete", input_sha256=sha256(raw).hexdigest(), routes=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("128", "256", "wan"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = wan() if args.case == "wan" else ltx(int(args.case))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
