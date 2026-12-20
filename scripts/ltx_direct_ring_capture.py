"""Compile a stallable LTX producer with direct, single-port K-group capture."""

import argparse
from functools import partial
import gzip
from hashlib import sha256
import json
from pathlib import Path

from graph_route_decision import Contract, Witness, select
from ltx_bank_window_choice import CONTROL, source
from ltx_spatial_pair_service import (
    ARENA, CHANNELS, DEPTH, LHS, N, PRIOR, RHS, STRIPES, TAPS, WIDTH, div_up, k_groups, layer,
)


TAP_DEPTH = STRIPES // TAPS
ARGUMENT_CAPS = (ARENA, ARENA - 256 * 1024)


def direct_capture(patches, groups, transform_ticks, planes, *, depth, arrival_period=0, writes=None,
                   stripes_per_patch=STRIPES):
    total = patches * stripes_per_patch
    write = [None] * total
    read = [None] * total
    resident = {}
    next_row = 0
    time = prepare_ready = 0
    available = []
    peak = 0
    for patch in range(patches):
        groups_ready = []
        for relative in groups:
            group = [patch * stripes_per_patch + row for row in relative]
            last = group[-1]
            while next_row < total and (next_row <= last or time < prepare_ready):
                slot = next_row % depth
                if slot in resident:
                    break
                arrival = next_row * arrival_period
                if arrival > time and next_row > last and arrival >= prepare_ready:
                    break
                time = max(time, arrival)
                resident[slot] = next_row
                write[next_row] = time
                next_row += 1
                time += 1
                peak = max(peak, len(resident))
            if next_row <= last:
                return None
            time = max(time, prepare_ready)
            for row in group:
                assert resident.pop(row % depth) == row
                read[row] = time
                time += 1
            prepare_ready = time + transform_ticks + div_up(planes * LHS, WIDTH)
            groups_ready.append(prepare_ready)
        available.append(groups_ready)
    assert not resident and next_row == total and peak <= depth
    assert len(set(read + write)) == 2 * total
    assert all(w < r < (write[i + depth] if i + depth < total else time)
               for i, (w, r) in enumerate(zip(write, read, strict=True)))
    if writes is not None:
        writes.extend(write)
    return (available, max(map(len, groups)) * WIDTH, depth * WIDTH, time, dict(
        occupied_ring_bytes=peak * WIDTH,
        last_write=write[-1] + 1,
        raw_source_bytes=total * WIDTH,
        copy_pass_removed=total * WIDTH,
        bank_schedule_sha256=sha256(json.dumps([write, read]).encode()).hexdigest(),
    ))


def price(calls, baseline, prices, count, argument_limit, mode, *, schedule=None, direct=None):
    rows = [layer(call, count, mode, True, *prices, schedule=schedule, argument_limit=argument_limit,
                  direct_capture=direct)
            for call in calls]
    if any(row is None for row in rows):
        return None
    inner = rows[0]["finish"] + baseline["bridge"]
    final = inner + rows[1]["finish"] + baseline["join"]
    peak = {"argument": max(batch["arg_reserved"] for row in rows for batch in row["batches"]),
            "result": max(batch["result_reserved"] for row in rows for batch in row["batches"])}
    bytes_removed = sum(batch.get("copy_pass_removed", 0) for row in rows for batch in row["batches"])
    raw_service_bytes = 2 * sum(count for row in rows for count in row["widths"]) * STRIPES * WIDTH
    if direct is None:
        raw_service_bytes *= 2
    plan = Witness((mode,), peak, dict(bridge=inner, final=final), 0, raw_service_bytes)
    detail = dict(
        minimum_argument=max(r["minimum_arg"] for r in rows),
        copy_pass_removed=bytes_removed,
        widths=[r["widths"] for r in rows],
        first_k=[r["batches"][0]["first_k_ready"] for r in rows],
        direct_banks=[[{field: b[field] for field in ("raw_ring", "occupied_ring_bytes", "last_write",
                                                      "copy_peak", "bank_schedule_sha256")}
                       for b in r["batches"]] for r in rows] if direct else None,
    )
    return plan, detail, rows


def run(resolution, *, threshold=False):
    archived = json.loads(gzip.decompress(CONTROL.read_bytes()))
    evidence = json.loads(gzip.decompress(PRIOR.read_bytes()))
    record = next(row for row in evidence["evidence"] if row["resolution"] == resolution)
    spatial = next(row for row in record["configurations"] if row["case"] == "spatial-sfc46")
    first, second = spatial["calls"][1:3]
    assert first["layer"].endswith(".0.conv1.conv") and second["layer"].endswith(".0.conv2.conv")
    count = first["modes"][0]["patches"]
    assert count == second["modes"][0]["patches"]
    planes, remainder = divmod(first["cold_rhs_bytes"], (CHANNELS // N) * len(k_groups()) * RHS)
    assert not remainder and planes > 0
    prices = (planes, archived["transform_ticks"], archived["inverse_ticks"], first["output_scalars"] * 2)
    anchors = {r["mode"]: r for r in archived["rows"] if r["resolution"] == resolution and r["cold"]}
    original = anchors["tap-paused"]
    window = source(144)
    cases = []
    for capacity in ((ARENA, 5 * ARENA // 8) if threshold else ARGUMENT_CAPS):
        static = {}
        for mode, anchor in anchors.items():
            verdict = price((first, second), anchor, prices, count, capacity, mode)
            if verdict:
                plan, detail, rows = verdict
                if capacity == ARENA:
                    assert rows == [anchor["first"], anchor["second"]]
                    assert plan.outputs["final"] == anchor["finish"]
                static[mode] = plan, detail
        window_row = price((first, second), original, prices, count, capacity, "bank-window", schedule=window)
        if window_row:
            static["bank-window"] = window_row[:2]
        incumbent = min((row[0] for row in static.values()), key=lambda w: (w.outputs["final"], w.identity))
        trial = {}
        for depth in (DEPTH, TAP_DEPTH):
            mode = f"direct-{depth}"
            checked = price((first, second), original, prices, count, capacity, mode,
                            direct=partial(direct_capture, depth=depth))
            if checked:
                trial[mode] = checked[:2]
        contract = Contract({"argument": capacity, "result": ARENA}, {"bridge": incumbent.outputs["bridge"]}, 0)
        chosen = select(incumbent, [row[0] for row in trial.values()], contract)
        result = dict(capacity=capacity, static=static, direct=trial, incumbent=incumbent, chosen=chosen)
        if threshold and capacity < ARENA:
            reference = cases[0]["incumbent"]
            deadline = Contract({"argument": capacity, "result": ARENA}, reference.outputs, 0)
            feasible = [row[0].identity[0] for row in (*static.values(), *trial.values())
                        if row[0].resource_eligible(deadline)
                        and all(row[0].outputs[name] <= limit for name, limit in deadline.deadlines.items())]
            result.update(reference_outputs=reference.outputs, matching_full_budget=feasible)
        cases.append(result)
        print(resolution, capacity, incumbent, chosen, flush=True)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, choices=(128, 256), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", action="store_true")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.resolution, threshold=args.threshold), default=vars,
                                      indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
