"""Join learned partial receiver errors, RHS residency and banked service."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from itertools import product
import json
from pathlib import Path

from ltx_partial_tile_accuracy import VECTORS, atomic_metrics, controls, frozen_ledger, panel_tiles, subset_metrics
from ltx_partial_tile_service import (
    ADD_RATES, N, PORTS, RHS_STATES, ROUTES, device_receiver, direct_plan, issue_trace, tile_schedules, transformed_plan,
)

from ltx_receiver_support_limits import controls as sign_controls, point_support


ROOT = Path(__file__).resolve().parents[1]
PITCH = 8
RATES = ADD_RATES
DIVISORS = (16, 32, 64)
PROFILES = tuple(product(PORTS, RHS_STATES, RATES))
MODES = ("direct-im2col", "spatial-f2")
LOCAL = (3, 5, 6, 9, 10, 12)


def masks():
    for receiver, definitions in VECTORS.items():
        for mask in range(1, 1 << len(definitions)):
            groups = tuple(group for i, group in enumerate(definitions) if (mask >> i) & 1)
            sites = tuple(sorted(set().union(*groups)))
            yield receiver, mask, sites, groups


def materialization_check(ledger):
    for row in ledger:
        plans = (direct_plan, transformed_plan)
        schemes = {x["scheme"]: x for x in row["schemes"]}
        for mode, build in zip(MODES, plans, strict=True):
            keys, _ = build(((0, 0), (0, 1), (1, 0), (1, 1)), row["channels"], "raster")
            projected = len(keys) * 8 * row["samples"] * (-(-row["outputs"] // N))
            assert projected == schemes[mode]["integer_partial_vectors"]
    return 2 * len(ledger)


@lru_cache(maxsize=256)
def service_profiles(channels, receiver, sites, groups):
    available = {}
    for port, state, rate in PROFILES:
        modes = []
        for mode in ROUTES:
            candidates = []
            for name, states in tile_schedules(sites, channels, PITCH, port, rate).items():
                if name.startswith(mode + "/") and state in states:
                    score = states[state]
                    first, last = device_receiver(score["outputs"], groups,
                                                  relu=receiver.startswith("relu"),
                                                  contrast=len(groups[0]) == 2)
                    candidates.append((last, first, score["rhs_refill_bytes"], name))
            modes.append(min(candidates, default=None))
        available[f"{port}/{state}/{rate}"] = tuple(modes)
    return available


def verdict(choices):
    direct, wino = choices
    if direct is None and wino is None:
        return "neither"
    if wino is None or (direct is not None and direct[0] < wino[0]):
        return "direct"
    if direct is None or wino[0] < direct[0]:
        return "winograd"
    return "tie"


def eligible(energy, errors, tolerance):
    return tuple(error * tolerance**2 <= energy for error in errors)


def compare():
    controls()
    sign_controls()
    keys = ("a", "a", "b", "c", "a")
    anchor = (37, 38, 40, 80, 85)
    stream, misses = issue_trace(keys, anchor, 2, "cold-stream")
    prefetched, charged = issue_trace(keys, anchor, 2, "cold-prefetch")
    assert misses == charged == 4 and prefetched[-1] < stream[-1]
    count = materialization_check(frozen_ledger())
    numerical, counters = Counter(), Counter()
    cohorts = defaultdict(Counter)
    witnesses = {}
    records = []
    geometry = {}
    removal = Counter()
    removal_masks = []
    for desc, region, tile, values in panel_tiles():
        channels = desc["channels"]
        operator = desc["operator"]
        terms = atomic_metrics(values)
        records.append([operator, region, list(tile), terms])
        support, removed = point_support(values[0], channels)
        removal.update(support)
        removal_masks.append(removed)
        per_tile = {}
        for receiver, mask, sites, groups in masks():
            energy, *error = subset_metrics(terms[receiver], mask)
            arch = service_profiles(channels, receiver, sites, groups)
            geometry.setdefault((channels, receiver, mask), arch)
            count_sites = len(sites)
            key = f"{receiver}/{count_sites}"
            for div in DIVISORS:
                passed = eligible(energy, error, div)
                pattern = "".join(str(int(x)) for x in passed)
                numerical[f"{key}/{div}/{pattern}"] += 1
                cohorts[operator, tile, receiver, mask, div].update((pattern,))
                for name, choices in arch.items():
                    prefix = f"{name}/{key}/{div}"
                    candidates = [s if ok else None for s, ok in zip(choices, passed, strict=True)]
                    raw, admitted = verdict(choices), verdict(candidates)
                    counters[f"{prefix}/{admitted}"] += 1
                    if raw in ROUTES and admitted in ROUTES and raw != admitted:
                        tag = f"{name}/{receiver}/{div}/{raw}-to-{admitted}"
                        counters[f"reversal/{tag}"] += 1
                        if tag not in witnesses:
                            witnesses[tag] = dict(operator=operator, region=region, tile=tile, mask=mask,
                                                  sites=sites, reference=energy, errors=error, times=choices)
                    if receiver in ("local", "relu") and mask in LOCAL:
                        per_tile[name, receiver, div, mask] = admitted
        for name, receiver, div in product((f"{p}/{s}/{r}" for p, s, r in PROFILES), ("local", "relu"), DIVISORS):
            adjacent = {per_tile[name, receiver, div, mask] for mask in (3, 5, 10, 12)}
            diagonal = {per_tile[name, receiver, div, mask] for mask in (6, 9)}
            if adjacent != diagonal:
                counters[f"equal-count-different/{name}/{receiver}/{div}"] += 1
            if (("direct" in adjacent and "winograd" in diagonal)
                    or ("winograd" in adjacent and "direct" in diagonal)):
                counters[f"equal-count-reversal/{name}/{receiver}/{div}"] += 1

    assert len(records) == 232 * 8
    dynamic = Counter()
    for (operator, tile, receiver, mask, div), values in cohorts.items():
        key = f"{receiver}/{div}"
        gain = min(values["10"], values["01"])
        dynamic[f"{key}/cohorts"] += 1
        dynamic[f"{key}/gain"] += gain
        dynamic[f"{key}/positive-cohorts"] += int(gain > 0)

    snapshots = []
    for channels, sites, port, rate in product((128, 256, 512, 1024),
                                               (((0, 0),), ((0, 0), (0, 1)), ((0, 0), (1, 1)),
                                                ((0, 0), (0, 1), (1, 0), (1, 1))), PORTS, RATES):
        detail = tile_schedules(sites, channels, PITCH, port, rate)
        measured = {route: {state: {key: val for key, val in score.items() if key != "outputs"}
                            for state, score in series.items()} for route, series in detail.items()}
        snapshots.append(dict(channels=channels, sites=sites, port=port, rate=rate, data=measured))
    return dict(records=records, counters=counters, numerical=numerical, fixed_vs_dynamic=dynamic,
                controls=count, witnesses=witnesses, snapshots=snapshots,
                oracle_relu_support=dict(counters=removal, masks=removal_masks),
                geometry=[[list(key), value] for key, value in sorted(geometry.items())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    result = compare()
    args.output.mkdir(parents=True, exist_ok=False)
    data = json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    (args.output / "report.json.gz").write_bytes(gzip.compress(data, mtime=0))
    print(f'{result["controls"]} archived full-tile command checks, {len(result["records"])} learned N128 tiles',
          flush=True)


if __name__ == "__main__":
    main()
