"""Compare receiver-safe precision masks over certified hardware periods."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path

from audit_streamed_rms_receiver import exact_pairs
from conv_budgeted_issues import weights
from conv_credit_cycle_bound import ROOT, cycle_certificate, encode, periodic_edges
from conv_lend_link_slots import evaluate
from conv_lend_period_witness import find
from conv_shared_join import cohort_inputs
from gemm_rms_periodic_program import compile_stream, hardware_settings
from streamed_rms_receiver import certify, gemm_tile, observed_moments, receiver_tile, residual


PROTOCOL = ROOT / "data/gemm-rms-periodic-20261216/protocol.json"
POLICIES = ("local", "pooled", "exact")
MASKS = range(16)


def numerics(source, spec, bits):
    matrices, epsilons = [], []
    for capture in source["captures"]:
        tile = gemm_tile(capture, source["weights"], source["outputs"], spec["range_lanes"],
                         spec["gemm_positions"], bits)
        addition = residual(capture, spec["gemm_positions"], source["outputs"], spec["residual_multiplier"])
        matrices.append(receiver_tile(tile, addition))
        epsilons.append(len(tile.reference) * (1 << (302 + spec["rms_epsilon_power"])))
    return matrices, epsilons


def accepted(tiles, epsilons, k):
    assert len(tiles) == 4
    bounds = [(r, deltas[-1][0]) for r, deltas in map(observed_moments, tiles)]
    reference = tuple(value for tile in tiles for value in tile.reference)
    eps = sum(epsilons)
    admission = {name: [] for name in POLICIES}
    for mask in MASKS:
        narrowed = tuple(i for i in range(len(tiles)) if mask & (1 << i))
        local = all(certify(bounds[i][1], 0, bounds[i][0] + epsilons[i], k, False) for i in narrowed)
        pooled = certify(sum(bounds[i][1] for i in narrowed), 0, eps + sum(bounds[i][0] for i in narrowed), k, False)
        changed = tuple(value + error for i, tile in enumerate(tiles)
                        for value, error in zip(tile.reference, tile.actual[-1 if i in narrowed else 0], strict=True))
        exact = exact_pairs(reference, changed, eps, k)
        assert not local or pooled
        assert not pooled or exact
        for name, valid in zip(POLICIES, (local, pooled, exact), strict=True):
            if valid:
                admission[name].append(mask)
    return admission


def schedule(mask, setting, spec, observed=None, early=0):
    timing = spec["replay"]
    ticks = timing["token_ticks"]
    program = compile_stream(mask, setting, timing["tile_count"], spec, observed, early)
    events, time, edges = periodic_edges(program, 1, ticks)
    relaxed, route, potentials, _ = cycle_certificate(edges, len(events))
    link = sum(elapsed for event, elapsed in zip(events, time, strict=True) if event.kind in ("F", "R"))
    witness = {}
    for calendar in timing["calendars"]:
        completed, _, _ = evaluate(program, calendar, ticks, lending=True)
        witness[calendar] = find(program, completed, timing, calendar)
    return dict(mask=mask, ratio=encode(relaxed), link=link, cycle=route, potential=potentials, witness=witness)


def interval(rows, allowed, calendar):
    lower = min(max(row["link"], Fraction(*row["ratio"])) for row in rows if row["mask"] in allowed)
    ranked = []
    for row in rows:
        witness = row["witness"][calendar]
        if row["mask"] in allowed and witness is not None:
            ranked.append((Fraction(witness["period"], witness["patterns"]), row["mask"]))
    if not ranked:
        return {"lower": encode(lower), "attained": None, "mask": None}
    period, action = min(ranked)
    assert lower <= period
    return {"lower": encode(lower), "attained": encode(period), "mask": action}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    spec = json.loads(raw)
    numeric = json.loads((ROOT / spec["numerical_protocol"]).read_bytes())
    hardware = [{"setting": setting, "rows": [schedule(mask, setting, spec) for mask in MASKS]}
                for setting in hardware_settings(spec)]
    cohorts = []
    counts = Counter()
    for _, original, cohort, _, _, captures, _ in cohort_inputs(numeric):
        source = dict(captures=captures, outputs=original["active_outputs"],
                      weights=weights(original["channels_per_band"], original["active_outputs"], cohort["family"]))
        cases = []
        for bits in spec["widths"]:
            tiles, epsilons = numerics(source, numeric, bits)
            policies = accepted(tiles, epsilons, spec["tolerance_denominator"])
            periods = [{calendar: {name: interval(h["rows"], masks, calendar) for name, masks in policies.items()}
                        for calendar in spec["replay"]["calendars"]} for h in hardware]
            cases.append(dict(bits=bits, masks=policies, periods=periods))
            for name in POLICIES:
                counts[f"{name}_masks_{bits}"] += len(policies[name])
        cohorts.append(dict(keys=cohort["keys"], family=cohort["family"], cases=cases))
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"protocol_sha256": sha256(raw).hexdigest(), "hardware": hardware, "cohorts": cohorts, "counts": counts}
    (args.output / "summary.json.gz").write_bytes(gzip.compress(json.dumps(report, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"hardware_graphs": len(hardware) * len(MASKS), "cohorts": len(cohorts), "counts": counts}),
          flush=True)


if __name__ == "__main__":
    main()
