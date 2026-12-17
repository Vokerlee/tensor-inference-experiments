"""Audit banked service on all partial receiver supports near issue crossovers."""

import argparse
from collections import Counter
import gzip
from itertools import combinations, permutations, product
import json
from pathlib import Path
from random import Random

from receiver_bank_precision import CASES, compare_all_sites, feasibility
from receiver_bank_service import (
    Operand, Ring, backward_deadline, bank_reads, direct_operands, retime_reads, service, winograd_operands,
)
from receiver_winograd_pipeline import pipeline
from spatial_receiver_issue_floor import materialization


ROOT = Path(__file__).resolve().parents[1]
CHANNELS = (64, 113, 114, 142, 143, 170, 171, 199, 200, 256)
SITE_SETS = [sites for count in range(1, 5) for sites in combinations(tuple(product(range(2), repeat=2)), count)]
PORTS = {
    "split128": (128, 1, False),
    "shared128": (128, 2, True),
    "alternate256": (256, 1, True),
}
PITCHES = (8, 24)
PREPARATION = {
    "free": (0, 0, 0),
    "cast-only": (0, 0, 256),
    "wide": (512, 512, 256),
    "narrow": (128, 128, 256),
}
PIPELINED = {"pipeline128": 128, "pipeline512": 512}
CAPACITIES = (256, 512, 1024, 4096)
TOLERANCES = (8, 16, 32)
MODES = {
    "direct": ("raster", "interleave"),
    "winograd": ("raster", "receiver"),
}


def prefix_oracle(operands, ring):
    """Independently optimize every prefix per bank by enumerating read orders."""
    completions = []
    for stop in range(1, len(operands) + 1):
        ids = {w for operand in operands[:stop] for w in operand.words}
        banks = [[] for _ in range(ring.banks)]
        for word in ids:
            bank, release, deadline = ring.window(word)
            banks[bank].append((release, deadline))

        def earliest(order, bank):
            t = -1
            for release, deadline in order:
                t = max(t + 1, release)
                while not ring.can_read(bank, t):
                    t += 1
                if t >= deadline:
                    return 10**9
            return t + 1

        completions.append(max(min(earliest(order, bank) for order in permutations(entries))
                               for bank, entries in enumerate(banks)))
    return completions


def controls():
    generator = Random(231217)
    compared = 0
    for banks, shared in product((2, 4), (True, False)):
        for _ in range(24):
            ring = Ring(8, 2, 40, banks, 2, 2 if banks == 2 else 1, shared)
            words = [(0, x, c) for x, c in product(range(5), range(2))]
            sets = tuple(tuple(generator.sample(words, k)) for k in (3, 3, 2, 3))
            operands = tuple(Operand(group, (0, 0), len(group)) for group in sets)
            actual = bank_reads(operands, ring)
            prefixes = [1 + max(actual[word] for operand in operands[:i + 1] for word in operand.words)
                        for i in range(len(operands))]
            assert prefixes == prefix_oracle(operands, ring)
            compared += len(prefixes)
    return compared


def paired_schedules(channels, sites, pitch, port):
    banks, gap, shared = PORTS[port]
    ring = Ring(pitch, channels, 512, banks, 128, gap, shared)
    result = {}
    footprint = None
    for mode, orders in MODES.items():
        for order in orders:
            factory = direct_operands if mode == "direct" else winograd_operands
            operands = factory(sites, channels, 256, order)
            assert len(operands) == materialization(channels, 256, sites)[mode]
            reads = bank_reads(operands, ring)
            assert reads is not None
            if footprint is None:
                footprint = set(reads)
            assert footprint == set(reads)
            profiles = {}
            for name, rates in PREPARATION.items():
                scores = service(sites, mode, operands, reads, *rates, issue_gap=1, matrix_latency=4,
                                 downstream_ticks=2)
                scores["latest_peak"] = retime_reads(operands, ring, scores)
                assert scores["latest_peak"] <= scores["staged_peak"]
                anchored = backward_deadline(sites, mode, operands, scores, *rates, issue_gap=1,
                                             matrix_latency=4, downstream_ticks=2)
                unchanged = anchored["prepare_starts"] == scores["prepare_starts"]
                scores["deadline_peak"] = scores["latest_peak"] if unchanged else retime_reads(operands, ring, anchored)
                scores["deadline_first"] = anchored["first"]
                assert anchored["last"] == scores["last"]
                del scores["prepare_starts"], scores["prepare_ends"]
                profiles[name] = scores
            for name, rate in PIPELINED.items():
                if mode == "direct":
                    scores = profiles["cast-only"].copy()
                else:
                    scores = pipeline(sites, operands, ring, reads, rate, cast_rate=256)
                    scores["deadline_peak"] = scores["latest_peak"]
                    scores["deadline_first"] = scores["first"]
                profiles[name] = scores
            result[f"{mode}/{order}"] = profiles
    return result


def mode_best(by_schedule, profile, capacity, allow_slack):
    best = {}
    for mode in MODES:
        feasible = []
        for schedule, scores in by_schedule.items():
            if not schedule.startswith(mode + "/"):
                continue
            row = scores[profile]
            if row["latest_peak"] <= capacity:
                feasible.append(((row["last"], row["first"]), schedule))
            if allow_slack and row["deadline_peak"] <= capacity:
                feasible.append(((row["last"], row["deadline_first"]), schedule))
        best[mode] = min(feasible, default=None)
    return best


def comparison(direct, winograd):
    if direct is None and winograd is None:
        return "neither"
    if winograd is None or (direct is not None and direct < winograd):
        return "direct"
    if direct is None or winograd < direct:
        return "winograd"
    return "tie"


def numeric_cases():
    records = {}
    for channels, pattern, bits in product(CHANNELS, CASES, (8, 4)):
        modes = compare_all_sites(channels, 256, pattern, bits)
        records[channels, pattern, bits] = {
            sites: {tol: {mode: feasibility(values, sites, tol) for mode, values in modes.items()}
                    for tol in TOLERANCES} for sites in SITE_SETS}
    return records


def run():
    numeric = numeric_cases()
    totals = Counter()
    witnesses = []
    measured = []
    for channels, sites, pitch, port in product(CHANNELS, SITE_SETS, PITCHES, PORTS):
        schedules = paired_schedules(channels, sites, pitch, port)
        trips = materialization(channels, 256, sites)
        direction = comparison(trips["direct"], trips["winograd"])
        for profile, capacity in product((*PREPARATION, *PIPELINED), CAPACITIES):
            best = mode_best(schedules, profile, capacity, True)
            forward_only = mode_best(schedules, profile, capacity, False)
            for mode in MODES:
                if best[mode] is not None and (forward_only[mode] is None or best[mode][0] < forward_only[mode][0]):
                    totals[f"slack/{profile}/{capacity}/{mode}"] += 1
            ready = {mode: choice[0][0] if choice is not None else None for mode, choice in best.items()}
            result = comparison(ready["direct"], ready["winograd"])
            totals[f"physical/{profile}/{capacity}/{result}"] += 1
            if result in MODES and direction in MODES and ready["direct"] is not None and ready["winograd"] is not None:
                if result != direction:
                    totals[f"reversal/{profile}/{capacity}/{direction}-to-{result}"] += 1
                    if profile in ("free", "wide", *PIPELINED) and capacity == CAPACITIES[-1]:
                        witnesses.append(dict(channels=channels, sites=sites, pitch=pitch, port=port,
                                              profile=profile, trips=trips, ready=ready))
            for pattern, bits, tol in product(CASES, (8, 4), TOLERANCES):
                masks = numeric[channels, pattern, bits][sites][tol]
                assert len({value["reference"] for value in masks.values()}) == 1
                wino = "winograd-separable" if profile in PIPELINED else "winograd"
                eligible = {"direct": masks["direct"]["pass_receiver"], "winograd": masks[wino]["pass_receiver"]}
                admissible = {mode: stamp if eligible[mode] else None for mode, stamp in ready.items()}
                admitted = comparison(admissible["direct"], admissible["winograd"])
                totals[f"joint/{profile}/{capacity}/a{bits}/{tol}/{admitted}"] += 1
        compact = {key: {profile: [score[field] for field in ("last", "first", "latest_peak", "staged_peak", "deadline_peak", "deadline_first")]
                         for profile, score in values.items()} for key, values in schedules.items()}
        scratch = {f"{order}/{profile}": [values[profile]["input_scratch_32b"], values[profile]["inverse_scratch_fp32"]]
                   for order, values in schedules.items() if order.startswith("winograd") for profile in PIPELINED}
        measured.append(dict(channels=channels, sites=sites, pitch=pitch, port=port, trips=trips,
                             reads=schedules["direct/raster"]["free"]["reads"], schedules=compact,
                             scratch_scalars=scratch))
    numeric_dump = [dict(channels=c, pattern=p, activation_bits=b,
                         scopes=[dict(sites=sites, outcomes=row) for sites, row in samples.items()])
                    for (c, p, b), samples in numeric.items()]
    return dict(control_prefixes=controls(), totals=totals, cases=measured, witnesses=witnesses,
                numerical=numeric_dump)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    result = run()
    args.output.mkdir(parents=True, exist_ok=False)
    data = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    (args.output / "report.json.gz").write_bytes(gzip.compress(data, mtime=0))
    print(f'{result["control_prefixes"]} independent prefix checks, {len(result["cases"])} paired configurations')


if __name__ == "__main__":
    main()
