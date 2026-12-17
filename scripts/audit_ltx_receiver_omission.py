"""Audit learned partial computation under tile-local and shared error budgets."""

import argparse
from collections import Counter
from functools import lru_cache
import gzip
from itertools import groupby, product
import json
from pathlib import Path

from ltx_partial_tile_accuracy import POINTS, VECTORS, panel_tiles
from ltx_partial_tile_service import ROUTES, device_receiver, tile_schedules
from ltx_receiver_omission import FULL, admits, compile_receiver, controls, direct_check, kept_sites
from receiver_omission_frontier import (
    best_region, checkpoint_budgets, controls as frontier_controls, exact_lattice, greedy_prefix,
    independent_tiles, possibilities, region_frontier,
)


ROOT = Path(__file__).resolve().parents[1]
DIVISORS = (16, 32, 64, 128)
PROFILES = ("warm-fit", "cold-prefetch")


@lru_cache(maxsize=256)
def time_options(channels, receiver, mask):
    """Project a declared early keep mask into the existing physical schedule."""
    groups = VECTORS[receiver]
    relu = receiver.startswith("relu")
    contrast = len(groups[0]) == 2
    sites = kept_sites(mask)
    zero_arrivals = dict.fromkeys(POINTS, 0)
    if not sites:
        first, final = device_receiver(zero_arrivals, groups, relu=relu, contrast=contrast)
        return {state: ((final, first, 0, "emit-zero"), None) for state in PROFILES}
    known = tile_schedules(sites, channels, 8, "alternate256", 512)
    records = {}
    for state in PROFILES:
        timings = []
        for route in ROUTES:
            choices = []
            for name, modes in known.items():
                if name.startswith(route + "/") and state in modes:
                    model = modes[state]
                    arrivals = zero_arrivals | model["outputs"]
                    first, final = device_receiver(arrivals, groups, relu=relu, contrast=contrast)
                    choices.append((final, first, model["rhs_refill_bytes"], name))
            timings.append(min(choices, default=None))
        records[state] = tuple(timings)
    return records


def time_choices(channels, receiver, tables):
    menu = {state: [] for state in PROFILES}
    for mask in range(FULL + 1):
        for state, routes in time_options(channels, receiver, mask).items():
            for route, timing in enumerate(routes):
                if timing is not None:
                    menu[state].append((timing, tables[route][mask], route, mask))
    return menu


def best_choice(choices, energy, divisor, full=False):
    return min((option for option in choices if (option[-1] == FULL or not full)
                and admits(option[1], energy, divisor)), default=None)


def checkpoint_storage(channels, step):
    """Conservative output staging and one raw source copy until each commit."""
    tiles = tuple(product(range(2), repeat=3))
    points = []
    for first in range(0, len(tiles), step):
        required = {(t + dt, 2 * y + dy, 2 * x + dx)
                    for t, y, x in tiles[first:first + step]
                    for dt, dy, dx in product(range(3), range(4), range(4))}
        points.append(len(required))
    return dict(raw_bytes=2 * max(points) * channels,
                raw_positions=max(points),
                dense_output_bytes=4 * 4 * 128 * step)


def append_region(cohorts, channels, operator, region, receiver, compiled, witnesses):
    refs, tables, scale = exact_lattice(compiled)
    total = sum(refs)
    partial = tuple(possibilities(channels, table) for table in tables)
    fixed_extent = tuple(possibilities(channels, table, allow_omission=False) for table in tables)
    frontier = region_frontier(partial)
    baseline = region_frontier(fixed_extent)
    report = []
    for div in DIVISORS:
        full = best_region(baseline, total, div)
        local = independent_tiles(partial, refs, div)
        shared = best_region(frontier, total, div)
        assert not full or shared is not None and shared[0] <= full[0]
        assert not local or shared is not None and shared[0] <= local[0]
        budgets = tuple(sum(refs[:i + 1]) // div**2 for i in range(len(refs)))
        prefix = best_region(region_frontier(partial, budgets), total, div)
        greedy = greedy_prefix(partial, budgets)
        checkpoints = [best_region(region_frontier(partial, checkpoint_budgets(budgets, step)), total, div)
                       for step in (2, 4)]
        unskipped_checkpoints = [
            best_region(region_frontier(fixed_extent, checkpoint_budgets(budgets, step)), total, div)
            for step in (1, 2, 4)
        ]
        for earlier, later in zip((prefix, *checkpoints), (*checkpoints, shared), strict=True):
            assert earlier is None or later is not None and earlier[0] >= later[0]
        assert prefix is None or shared is not None and shared[0] <= prefix[0]
        assert local is None or prefix is not None and prefix[0] <= local[0]
        assert greedy is None or prefix is not None and prefix[0] <= greedy[0]
        key = f"{receiver}/{div}"
        cohorts[f"{key}/regions"] += 1
        cohorts[f"{key}/baseline"] += int(full is not None)
        cohorts[f"{key}/shared"] += int(shared is not None)
        cohorts[f"{key}/local"] += int(local is not None)
        cohorts[f"{key}/rescued"] += int(full is None and shared is not None)
        cohorts[f"{key}/local-missed"] += int(local is None and shared is not None)
        if full is not None and shared is not None:
            gain = full[0] - shared[0]
            cohorts[f"{key}/baseline-issues"] += full[0]
            cohorts[f"{key}/saved-issues"] += gain
            cohorts[f"{key}/improved-regions"] += int(gain > 0)
            if gain > 0:
                row = dict(operator=operator, region=region, reference_energy=total / scale, full_issues=full[0],
                           shared_issues=shared[0], error=shared[1] / scale,
                           plan=[[x.route, x.keep] for x in shared[2]])
                if key not in witnesses or witnesses[key]["gain"] < gain:
                    witnesses[key] = dict(gain=gain, **row)
        if local is not None and shared is not None:
            cohorts[f"{key}/shared-over-local"] += local[0] - shared[0]
            cohorts[f"{key}/beat-local-regions"] += int(shared[0] < local[0])
        cohorts[f"{key}/prefix"] += int(prefix is not None)
        cohorts[f"{key}/greedy"] += int(greedy is not None)
        cohorts[f"{key}/global-over-prefix-coverage"] += int(prefix is None and shared is not None)
        cohorts[f"{key}/greedy-stranded"] += int(prefix is not None and greedy is None)
        for step, candidate in zip((2, 4), checkpoints, strict=True):
            cohorts[f"{key}/checkpoint-{step}"] += int(candidate is not None)
            if candidate is not None and shared is not None:
                cohorts[f"{key}/checkpoint-{step}-extra-issues"] += candidate[0] - shared[0]
        for step, candidate in zip((1, 2, 4), unskipped_checkpoints, strict=True):
            cohorts[f"{key}/full-checkpoint-{step}"] += int(candidate is not None)
        if prefix is not None and shared is not None:
            cohorts[f"{key}/prefix-extra-issues"] += prefix[0] - shared[0]
            cohorts[f"{key}/prefix-cost-gap-regions"] += int(prefix[0] > shared[0])
        if prefix is not None and greedy is not None:
            cohorts[f"{key}/greedy-extra-issues"] += greedy[0] - prefix[0]
        report.append([div, *(short(entry, scale) for entry in
                              (full, local, shared, prefix, greedy, *checkpoints, *unskipped_checkpoints))])
    return report


def short(label, scale):
    if label is None:
        return None
    issues, score, plan = label
    return [issues, score / scale, [[row.route, row.keep] for row in plan]]


def append_time(time_totals, channels, receiver, energy, tables):
    for state, choices in time_choices(channels, receiver, tables).items():
        for div in DIVISORS:
            baseline = best_choice(choices, energy, div, full=True)
            selected = best_choice(choices, energy, div)
            key = f"{receiver}/{div}/{state}"
            time_totals[f"{key}/tiles"] += 1
            if baseline is not None:
                assert selected is not None
                gain = baseline[0][0] - selected[0][0]
                assert gain >= 0
                time_totals[f"{key}/baseline"] += 1
                time_totals[f"{key}/baseline-ticks"] += baseline[0][0]
                time_totals[f"{key}/saved-ticks"] += gain
                time_totals[f"{key}/faster"] += int(gain > 0)
                time_totals[f"{key}/faster-by-16"] += int(gain > 16)
                time_totals[f"{key}/faster-by-64"] += int(gain > 64)
            if selected is not None:
                time_totals[f"{key}/eligible"] += 1
                time_totals[f"{key}/all-zero"] += int(selected[-1] == 0)
            if baseline is None and selected is not None:
                time_totals[f"{key}/rescued"] += 1


def compare():
    checked = controls()
    exact_cases = frontier_controls()
    time_totals = Counter()
    cohorts = Counter()
    witnesses = {}
    local_witnesses = []
    records, summaries = [], []
    for (number, region), tiles in groupby(panel_tiles(), key=lambda row: (row[0]["operator"], row[1])):
        region_metrics = {receiver: [] for receiver in VECTORS}
        seen = []
        for description, _, index, values in tiles:
            channels = description["channels"]
            seen.append(index)
            for receiver in VECTORS:
                energy, tables = compile_receiver(values, receiver)
                if region == 0 and index == (0, 0, 0):
                    direct_check(values, receiver, (energy, tables))
                    checked += 2 * (FULL + 1)
                append_time(time_totals, channels, receiver, energy, tables)
                region_metrics[receiver].append((energy, tables))
        assert tuple(seen) == tuple(product(range(2), repeat=3))
        for receiver, compiled in region_metrics.items():
            decisions = append_region(cohorts, channels, number, region, receiver, compiled, witnesses)
            records.append([number, region, receiver, decisions])
            summaries.append([number, region, receiver, compiled])
            if number in (0, 44) and region == 0:
                local_witnesses.append([number, receiver, decisions])
    assert len(records) == 232 * len(VECTORS)
    return dict(control_configurations=checked, frontier_configurations=exact_cases, region=cohorts,
                physical=time_totals, witnesses=witnesses, records=records,
                error_tables=summaries, selected_controls=local_witnesses,
                checkpoint_bytes={channels: {step: checkpoint_storage(channels, step) for step in (1, 2, 4, 8)}
                                  for channels in (128, 256, 512, 1024)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    result = compare()
    args.output.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    (args.output / "report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f'{len(result["records"])} learned region receivers, {result["control_configurations"]} materialized '
          f'error checks and {result["frontier_configurations"]} exhaustive frontier checks', flush=True)


if __name__ == "__main__":
    main()
