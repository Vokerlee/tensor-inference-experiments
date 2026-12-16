"""Use directional projection bounds alongside a recomputed RMS certificate."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from conv_budgeted_issues import round_group, weights
from conv_credit_cycle_bound import ROOT
from conv_lattice_promotion import raw_integer, source_arrays
from conv_shared_join import box_rows, cohort_inputs, group_ranges, overlap
from gemm_dual_receiver import CANONICAL, best, budgets, build, load_inputs as dual_inputs, predicate
from gemm_rms_periodic import numerics
from gemm_rms_wide_observation import PAIRS


PROTOCOL = ROOT / "data/gemm-heterogeneous-receiver-20261216/protocol.json"
POLICIES = ("axis", "directional", "directional_priced")


def load_inputs(raw):
    spec = json.loads(raw)
    inherited = (ROOT / spec["parent_protocol"]).read_bytes()
    assert sha256(inherited).hexdigest() == spec["parent_protocol_sha256"]
    dual, parent, numeric = dual_inputs(inherited)
    spec["converter_slots"] = dual["converter_slots"]
    assert spec["projected_output"]
    return spec, parent, numeric


def signed_interval(bands, signs):
    oriented = [(a, b) if sign > 0 else (-b, -a)
                for (a, b), sign in zip(bands, signs, strict=True)]
    return sum(a for a, _ in oriented), sum(b for _, b in oriented)


def projection_boxes(tiles, captures, filters, outputs, bits, numeric, spec):
    pattern = spec["projection_signs"]
    signs = [pattern[i % len(pattern)] for i in range(outputs)]
    channels = len(filters) // outputs
    directional = tuple(sum(sign * filters[o * channels + c][4] for o, sign in enumerate(signs))
                        for c in range(channels))
    ranges = group_ranges((directional,), numeric["range_lanes"])
    pos = numeric["gemm_positions"]
    row_signs = [sign for sign in signs for _ in pos]
    all_boxes = []
    for tile, capture in zip(tiles, captures, strict=True):
        original = source_arrays(capture)
        rows = [tuple(raw_integer(lane[p]) << 17 for lane in original) for p in pos]
        residuals = [round_group(row, bits)[1] for row in rows]
        # The unchanged residual is present in the RMS branch. Its
        # projection shifts the reference without changing the error.
        bias = numeric["residual_multiplier"] * sum(
            (raw_integer(original[o][p]) << 18) * sign for o, sign in enumerate(signs) for p in pos
        )
        refs = box_rows(rows, ranges, numeric["range_lanes"])
        deltas = box_rows(residuals, ranges, numeric["range_lanes"])
        projection = sum(a for a, _ in refs) + bias, sum(b for _, b in refs) + bias
        projected_error = sum(a for a, _ in deltas), sum(b for _, b in deltas)
        axis = signed_interval(tile.box, row_signs), signed_interval(tile.errors[-1], row_signs)
        tightened = overlap(axis[0], projection), overlap(axis[1], projected_error)
        all_boxes.append((axis, tightened))
    return all_boxes


def projected_budget(boxes, which, epsilon, limit):
    ref, errors = zip(*(tile[which] for tile in boxes), strict=True)
    return epsilon, [max(a, -b, 0) for a, b in ref], [limit * max(-a, b) for a, b in errors]


def menus(rms, axis, directional):
    base = (0, 0, 0)
    accepted = {"axis": [base], "directional": [base]}
    counts = Counter()
    for narrow, observed in PAIRS:
        if narrow == 0:
            continue
        for early in range(16):
            if early & observed != early or not predicate(rms, narrow, observed, CANONICAL, early):
                continue
            counts["rms_prefix"] += 1
            axis_safe = predicate(axis, narrow, observed, CANONICAL, early)
            better_safe = predicate(directional, narrow, observed, CANONICAL, early)
            assert not axis_safe or better_safe
            if axis_safe:
                accepted["axis"].append((narrow, observed, early))
            if better_safe:
                accepted["directional"].append((narrow, observed, early))
    return accepted, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    spec, parent, numeric = load_inputs(raw)
    k = parent["tolerance_denominator"]
    eps = 1 << spec["projection_epsilon_power"]
    tolerance = spec["projection_tolerance_denominator"]
    cohorts = []
    counts = Counter()
    for _, n, group, _, _, captures, _ in cohort_inputs(numeric):
        source = dict(captures=captures, outputs=n["active_outputs"],
                      weights=weights(n["channels_per_band"], n["active_outputs"], group["family"]))
        cases = []
        for bits in parent["widths"]:
            tiles, epsilon = numerics(source, numeric, bits)
            rms, = budgets((tiles,), sum(epsilon), k)
            boxes = projection_boxes(tiles, captures, source["weights"], n["active_outputs"], bits, numeric, spec)
            allowed, considered = menus(rms, projected_budget(boxes, 0, eps, tolerance),
                                        projected_budget(boxes, 1, eps, tolerance))
            counts.update(considered)
            cases.append(dict(bits=bits, boxes=boxes, menus=allowed, timing=[]))
        cohorts.append(dict(keys=group["keys"], family=group["family"], cases=cases))
    all_cases = [case for group in cohorts for case in group["cases"]]
    actions = sorted({action for case in all_cases for action in case["menus"]["directional"]})
    hardware = []
    pricey = dict(parent, service=dict(parent["service"],
                  observation=parent["service"]["observation"] + spec["extra_directional_ticks"]))
    for frames in parent["frame_slots"]:
        slots = frames, spec["converter_slots"]
        rows = {action: build(action, slots, parent, spec) for action in actions}
        priced = {action: build(action, slots, pricey, spec) for action in actions}
        hardware.append(dict(slots=slots, equal_cost=list(rows.values()), priced=list(priced.values())))
        for case in all_cases:
            entry = {}
            for calendar in parent["replay"]["calendars"]:
                axis = [(action, CANONICAL) for action in case["menus"]["axis"]]
                directional = [(action, CANONICAL) for action in case["menus"]["directional"]]
                entry[calendar] = {
                    "axis": best(axis, rows, slots, calendar, spec, parent),
                    "directional": best(directional, rows, slots, calendar, spec, parent),
                    "directional_priced": best(directional, priced, slots, calendar, spec, pricey),
                }
            case["timing"].append(entry)
    result = dict(protocol_sha256=sha256(raw).hexdigest(), hardware=hardware, cohorts=cohorts, counts=counts)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(json.dumps(result, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"actions": len(actions), "rms_prefix": counts["rms_prefix"]}), flush=True)


if __name__ == "__main__":
    main()
