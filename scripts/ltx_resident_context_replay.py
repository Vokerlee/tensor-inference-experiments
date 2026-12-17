"""Price sharing complete RHS planes and transient accumulators in hardware."""

import argparse
from collections import Counter, OrderedDict
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from math import ceil
from pathlib import Path
from zipfile import ZipFile

from inverse_state_schedule import RASTER, expression, identity, ready_program
from ltx_banked_lowering_schedule import LHS_BYTES, MODES, OPERAND_BYTES, RHS_BYTES, load
from ltx_inverse_capacity_replay import anchors, feeder
from partial_context_schedule import study as small_frontiers


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-17-ltx-inverse-state-schedule"
VEC = 512
DEFAULT_CAPS = (16384, 16896, 24576, 32768, 65536, 2097152)


def spatial_steps():
    """Track persistent sums separately from the just-arrived plane."""
    nodes, sinks = expression("spatial", RASTER)
    program = ready_program(nodes, sinks, RASTER)
    remaining = Counter(identity(ref) for parents in nodes for ref in parents)
    remaining.update(sinks)
    live = set()
    phases = {}
    for step in program["milestones"]:
        plane = step["leaf"]
        before = len(live)
        internal = before
        live.add(plane)
        for node in step["operations"]:
            for operand in map(identity, nodes[node - 16]):
                remaining[operand] -= 1
                if remaining[operand] == 0:
                    live.remove(operand)
            live.add(node)
            internal = max(internal, len(live) - int(plane in live))
        # A plane that remains alive becomes a persistent value before
        # the shared accumulator is reused. Account for the move.
        transfer = int(plane in live)
        phases[plane] = dict(before=before, after=len(live), inside=max(internal, len(live)),
                             moves=transfer, adds=len(step["operations"]))
    assert live == set(sinks) and len(live) == 4 and len(nodes) == 32
    return phases


def result_cut(group, scratch, stages, private=False):
    """Fixed reservation across a cohort, accounting for the shared accumulators."""
    persistent = peak_total = 0
    for stage in stages.values():
        level = group * stage["before"]
        peak = level
        for _ in range(group):
            peak = max(peak, level - stage["before"] + stage["inside"])
            level += stage["after"] - stage["before"]
        assert level == group * stage["after"]
        persistent = max(persistent, peak)
        peak_total = max(peak_total, peak + min(group, scratch))
    if private:
        # Beam-free static baseline with permissive in-place aliasing.
        return dict(result_bytes=group * 5 * VEC, ingress_bytes=0, total_bytes=group * 5 * VEC)
    return dict(result_bytes=persistent * VEC, ingress_bytes=min(group, scratch) * VEC,
                total_bytes=peak_total * VEC)


def parent():
    manifest = json.loads((PARENT / "index.json").read_bytes())
    payload = (PARENT / "evidence.zip").read_bytes()
    digest = sha256(payload).hexdigest()
    assert any(item["archive"] == "evidence.zip" and item["sha256"] == digest
               for item in manifest["files"])
    with ZipFile(PARENT / "evidence.zip") as archive:
        data = json.loads(gzip.decompress(archive.read("schedule.json.gz")))
    return data["capacity"], digest


@lru_cache(maxsize=256)
def ready_specs(channels, mask, shared):
    plan = feeder(MODES[1], channels, mask, RASTER, shared)
    if plan is None:
        return None
    planes = []
    for plane in RASTER:
        selected = sorted(key for key in plan["requests"] if key[0] == plane)
        groups = [tuple(sorted(plan["requests"][key])) for key in selected]
        assert all(tuple(row[0] for row in group) == tuple(range(8)) for group in groups)
        planes.append((selected, groups))
    return planes, (OPERAND_BYTES - plan["lhs_packets"] * LHS_BYTES) // RHS_BYTES


@lru_cache(maxsize=64)
def compiled(channels, panels, mask, shared, group, scratch, matrix_ticks, banks):
    """Compile feed release envelopes for K-major subcohorts of a plane."""
    data = ready_specs(channels, mask, shared)
    if data is None:
        return None
    planes, slots = data
    slots = min(slots, banks)
    assert slots >= 1
    cache = OrderedDict()
    loads = issues = 0
    records = []
    lifetimes = spatial_steps()
    for panel, start in product(range(panels), range(0, 8, group)):
        stop = min(8, start + group)
        phases = []
        for plane, (weights, requests) in enumerate(planes):
            for chunk in range(start, stop, scratch):
                count = min(scratch, stop - chunk)
                earliest = duration = 0
                for weight, refs in zip(weights, requests, strict=True):
                    key = (panel, weight)
                    miss_cost = 0
                    if key not in cache:
                        if len(cache) == slots:
                            cache.popitem(last=False)
                        cache[key] = None
                        loads += 1
                        miss_cost = ceil(RHS_BYTES / 4096)
                    cache.move_to_end(key)
                    for index, (_, _, time) in enumerate(refs[chunk:chunk + count]):
                        cost = matrix_ticks + (miss_cost if index == 0 else 0)
                        earliest = max(time, earliest) + cost
                        duration += cost
                        issues += 1
                phases.append((count, earliest, duration, lifetimes[plane]["adds"], lifetimes[plane]["moves"]))
        records.append((stop - start, phases))
    assert issues == sum(len(weights) for weights, _ in planes) * 8 * panels
    assert loads <= panels * ceil(8 / group) * sum(len(weights) * ceil(group / scratch)
                                                     for weights, _ in planes)
    if slots >= max(len(weights) for weights, _ in planes):
        # Each plane survives every subgroup of the same cohort.
        assert loads <= panels * ceil(8 / group) * sum(len(weights) for weights, _ in planes)
        if group == 8:
            assert loads == panels * sum(len(weights) for weights, _ in planes)
    return records, loads, issues, slots


def timed(trace, vector_rate, private):
    batches, loads, issues, slots = trace
    tick = 0
    work = moves = idle = 0
    for count, phases in batches:
        for tiles, ready, duration, adds, copies in phases:
            new_tick = max(tick + duration, ready)
            idle += new_tick - (tick + duration)
            tick = new_tick
            moves += tiles * (0 if private else copies)
            work += tiles * adds
            ticks = ceil(tiles * (adds + (0 if private else copies)) / vector_rate)
            tick += ticks
        tick += count * 4 * 4
    return dict(time=tick, rhs_loads=loads, rhs_bytes=loads * RHS_BYTES, issues=issues, rhs_slots=slots,
                vec_adds=work, vec_moves=moves, input_idle=idle)


def profiles(ledger):
    data, digest = parent()
    reference_cases = {(row["operator"], row["region"], row["shared_ports"], row["matrix_ticks"], row["vector_ops"]): row
                       for row in data["profiles"]}
    stages = spatial_steps()
    all_profiles = []
    for operator, region, channels, panels, mask in anchors(ledger):
        for shared, matrix_ticks, vector_ops in product((False, True), (1, 4), (1, 4)):
            old = reference_cases[operator, region, shared, matrix_ticks, vector_ops]
            rows = []
            for group in range(1, 9):
                for scratch in sorted({1, min(2, group), min(4, group), group}):
                    rhs_limits = (8, 24, 128) if group == 8 and scratch in (1, 4, 8) else (128,)
                    for rhs_bound in rhs_limits:
                        trace = compiled(channels, panels, mask, shared, group, scratch, matrix_ticks, rhs_bound)
                        if trace is None:
                            continue
                        private = scratch == group and rhs_bound == 128
                        if private:
                            reference = old["records"]["spatial_raster32"][str(group)]
                            private_time = timed(trace, vector_ops, True)
                            assert private_time["time"] == reference["last_spatial"]
                            assert private_time["rhs_loads"] == reference["rhs_loads"]
                            rows.append(dict(group=group, scratch=scratch, rhs_bound=rhs_bound, private=True,
                                             **result_cut(group, scratch, stages, True), **private_time))
                        rows.append(dict(group=group, scratch=scratch, rhs_bound=rhs_bound, private=False,
                                         **result_cut(group, scratch, stages), **timed(trace, vector_ops, False)))
            frontier = {}
            for capacity in DEFAULT_CAPS:
                direct = [case["last_spatial"] for case in old["records"]["im2col"].values()
                          if case is not None and case["reserved_result"] <= capacity]
                mixed = [case["last_spatial"] for case in old["records"]["spatial_mixed_state"].values()
                         if case is not None and case["reserved_result"] <= capacity]
                eligible = [row for row in rows if row["rhs_bound"] == 128]
                frontier[str(capacity)] = dict(
                    direct=min(direct, default=None), mixed=min(mixed, default=None),
                    private=min((row["time"] for row in eligible if row["private"] and
                                 row["total_bytes"] <= capacity), default=None),
                    resident=min((row["time"] for row in eligible if not row["private"] and
                                  row["total_bytes"] <= capacity), default=None),
                    external=min((row["time"] for row in eligible if not row["private"] and
                                  row["result_bytes"] <= capacity and row["scratch"] == 1), default=None),
                )
            all_profiles.append(dict(operator=operator, region=region, channels=channels, panels=panels,
                                     shared=shared, matrix_ticks=matrix_ticks, vector_ops=vector_ops,
                                     rows=rows, frontier=frontier))
    return dict(parent=digest, stages=stages, profiles=all_profiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    small = small_frontiers()
    ledger, _, _ = load()
    hardware = profiles(ledger)
    assert len(hardware["profiles"]) == 120
    result = dict(**small, hardware=hardware)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(
        json.dumps(result, allow_nan=False).encode(), mtime=0))
    print("Verified 120 bank/shape/service profiles and preserved the exact abstract frontier", flush=True)


if __name__ == "__main__":
    main()
