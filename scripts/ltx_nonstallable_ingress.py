"""Price an independent ingress FIFO for a connected LTX decoder pair."""

import argparse
from bisect import bisect_right
from functools import lru_cache, partial
import gzip
from hashlib import sha256
import json
from pathlib import Path

from ltx_bank_window_choice import source
from ltx_direct_ring_capture import CONTROL, PRIOR, TAP_DEPTH, direct_capture
from ltx_nonstallable_source import overlap_plans
from ltx_spatial_pair_service import (
    ARENA, CHANNELS, DEPTH, N, RHS, STRIPES, WIDTH, div_up, k_groups, layer, prepare, source_schedule,
)


STUDY = CONTROL.parent.parent / "2026-12-20-ltx-direct-ring-capture"
CAP = 5 * ARENA // 8
SOURCE_MODES = ("deep", "paused", "tap-paused", "striped")


def fifo_peak(writes, period):
    assert all(tick >= row * period for row, tick in enumerate(writes))
    assert all(left < right for left, right in zip(writes, writes[1:]))
    # Occupancy can increase only at arrival. Release on that tick
    # qualifies because bypass and simultaneous pop/push are allowed.
    peaks = (row + 1 - bisect_right(writes, row * period) for row in range(len(writes)))
    return max(peaks)


def fifo_floor(stripes, depth, period):
    offered_window = (stripes - 1) * period + 1
    return max(0, stripes - (offered_window + depth) // 2)


def direct(patches, groups, transform_ticks, planes, *, depth, period):
    writes = []
    result = direct_capture(patches, groups, transform_ticks, planes, depth=depth,
                            arrival_period=period, writes=writes)
    if result is None:
        return None
    ready, holding, ring, finish, detail = result
    assert len(writes) == STRIPES * patches and ring == depth * WIDTH
    peak = fifo_peak(writes, period)
    lower = fifo_floor(len(writes), depth, period)
    assert peak >= lower
    return ready, holding + peak * WIDTH, ring, finish, dict(
        fifo_bytes=peak * WIDTH, fifo_floor_bytes=lower * WIDTH,
        capture_bytes=holding, ingress_commit=writes[-1] + 1, **detail,
    )


def ordinary(patches, groups, transform_ticks, planes, *, schedule, copy_budget, period):
    # Preserve the static bank pattern. Dilation is a legal construction
    # for the slower rate; it is not an exhaustive retiming of that pattern.
    admissions = []
    prepared = prepare(patches, schedule, groups, transform_ticks, planes, copy_budget, admissions=admissions)
    if prepared is None:
        return None
    ready, copies = prepared
    writes = [start + tick for start in admissions for tick in schedule["write"]]
    peak = fifo_peak(writes, period)
    return ready, copies + peak * WIDTH, schedule["ring_bytes"], schedule["copy_finish"], dict(
        fifo_bytes=peak * WIDTH, fifo_floor_bytes=None, capture_bytes=copies,
        ingress_commit=writes[-1] + 1,
    )


def summarize(rows, baseline):
    first, second = rows
    bridge = first["finish"] + baseline["bridge"]
    return dict(
        first=bridge, final=bridge + second["finish"] + baseline["join"],
        argument_bytes=max(r["minimum_arg"] for r in rows),
        reserved_argument_bytes=max(b["arg_reserved"] for r in rows for b in r["batches"]),
        result_bytes=max(b["result_reserved"] for r in rows for b in r["batches"]),
        widths=[r["widths"] for r in rows],
        batches=[[{key: b[key] for key in ("fifo_bytes", "fifo_floor_bytes", "capture_bytes",
                                           "ingress_commit", "raw_ring", "last_k_ready")}
                  for b in r["batches"]] for r in rows],
    )


def compare(calls, count, baseline, prices, capacity, period, schedules):
    def replay(factory):
        capture = lru_cache(maxsize=None)(factory)
        rows = [layer(call, count, "paced", True, *prices, argument_limit=capacity,
                      direct_capture=lambda p, groups, t, n: capture(p, tuple(map(tuple, groups)), t, n))
                for call in calls]
        return None if any(row is None for row in rows) else summarize(rows, baseline)

    layouts = {f"direct-{depth}": replay(partial(direct, depth=depth, period=period))
               for depth in (TAP_DEPTH, DEPTH)}
    # Include the fastest admitted copies and two smaller credit limits,
    # allowing static preparation to trade copy storage against admission.
    for name, pattern in schedules.items():
        schedule = {**pattern, "write": [period * t for t in pattern["write"]],
                    "read": [period * t for t in pattern["read"]],
                    "copy_finish": 1 + period * (pattern["copy_finish"] - 1)}
        for scratch in (STRIPES * WIDTH // 3, STRIPES * WIDTH, count * STRIPES * WIDTH):
            layouts[f"{name}-{scratch}"] = replay(partial(
                ordinary, schedule=schedule, copy_budget=scratch, period=period))
    return layouts


def run(resolution):
    assert fifo_peak([0, 1, 2], 1) == 0
    assert fifo_peak([0, 2, 4], 1) == 1
    assert fifo_floor(8, 2, 1) == 3
    archived = json.loads(gzip.decompress(CONTROL.read_bytes()))
    evidence = json.loads(gzip.decompress(PRIOR.read_bytes()))
    anchor = next(row for row in evidence["evidence"] if row["resolution"] == resolution)
    spatial = next(row for row in anchor["configurations"] if row["case"] == "spatial-sfc46")
    first, second = spatial["calls"][1:3]
    assert first["layer"].endswith(".0.conv1.conv") and second["layer"].endswith(".0.conv2.conv")
    count = first["modes"][0]["patches"]
    assert count == second["modes"][0]["patches"]
    planes, rest = divmod(first["cold_rhs_bytes"], (CHANNELS // N) * len(k_groups()) * RHS)
    assert not rest
    prices = (planes, archived["transform_ticks"], archived["inverse_ticks"], first["output_scalars"] * 2)
    baseline = next(r for r in archived["rows"] if r["resolution"] == resolution and r["cold"]
                    and r["mode"] == "tap-paused")
    schedules = {mode: source_schedule(mode, k_groups()) for mode in SOURCE_MODES}
    schedules["bank-window"] = source(144)
    for count_overlap in (352, 431):
        plans = overlap_plans(count_overlap, k_groups())
        assert plans is not None
        schedules[f"deadline-read-{count_overlap}"] = {**plans["first_k"], "write": list(range(STRIPES))}
    threshold_file = STUDY / f"threshold-{resolution}.json"
    reference = json.loads(threshold_file.read_bytes())
    # Input archive records are pinned; confirm the paced replay uses the same full-budget anchor.
    cases = reference["cases"] if isinstance(reference, dict) else reference
    target = cases[-1]["reference_outputs"]
    assert target["bridge"] == baseline["first"]["finish"] + baseline["bridge"]
    assert target["final"] == baseline["finish"]
    verified = {}
    for period in (1, 2):
        for capacity in (CAP, ARENA):
            key = f"{period}/{capacity}"
            layouts = compare((first, second), count, baseline, prices, capacity, period, schedules)
            verified[key] = layouts
            admissible = [(v["final"], v["first"], k) for k, v in layouts.items() if v is not None]
            matches = sorted(k for k, v in layouts.items() if v and v["first"] <= target["bridge"]
                             and v["final"] <= target["final"])
            print(key, min(admissible, default=None), matches, flush=True)
    floors = {}
    groups = k_groups()
    for depth in (TAP_DEPTH, DEPTH):
        for width in range(1, count + 1):
            stripes = width * STRIPES
            queue = fifo_floor(stripes, depth, 1) * WIDTH
            holding = max(map(len, groups)) * WIDTH
            encoded = width * len(groups) * planes * (RHS // N)
            floors[f"{depth}/{width}"] = dict(fifo_bytes=queue,
                                             argument_bytes=depth * WIDTH + holding + encoded + WIDTH + 2 * RHS + queue)
    return dict(
        status="complete", resolution=resolution,
        threshold_sha256=sha256(threshold_file.read_bytes()).hexdigest(),
        target=target, stallable_small_cap=cases[-1]["incumbent"], full_rate_floors=floors,
        profiles=verified,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, choices=(128, 256), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.resolution), indent=2) + "\n")


if __name__ == "__main__":
    main()
