"""Prove a legal Winograd issue width from causally available code ranges."""

import argparse
from fractions import Fraction
import gzip
import io
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from conv_credit_cycle_bound import encode, solve
from conv_fused_contrast import READOUTS, emit_contrast, live_planes
from conv_lattice_promotion import raw_integer, source_arrays
from conv_lend_link_slots import evaluate
from conv_lend_period_witness import find
from conv_link_event_program import Program, WinogradTail, compile_tile
from conv_matched_fusion import PROTOCOL as MATCHED_PROTOCOL
from conv_matched_fusion import cases as matched_cases
from conv_matched_fusion import bf16_integer, common_quantize
from conv_receiver_schedule import ROOT, frozen
from conv_supported_release_service import plane_order
from lowbit_convolution_vector_contract import BT


PROTOCOL = ROOT / "data/conv-causal-width-20261216/protocol.json"


def cases():
    study = json.loads(PROTOCOL.read_bytes())
    frozen(MATCHED_PROTOCOL.relative_to(ROOT), study["matched_protocol_sha256"])
    payload = frozen(study["matched_evidence"], study["matched_evidence_sha256"])
    with ZipFile(io.BytesIO(payload)) as archive:
        matched = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    model, spec, link, rates, raw = matched_cases()
    values = {(tuple(row["key"]), row["family"], row["channels"]): row for row in matched["values"]}
    return study, model, spec, link, rates, raw, values


def extents(rows):
    return [(min(column), max(column)) for column in zip(*rows, strict=True)]


def interval_sum(gains, bounds):
    low = high = 0
    for gain, (lo, hi) in zip(gains, bounds, strict=True):
        low += min(gain * lo, gain * hi)
        high += max(gain * lo, gain * hi)
    return max(-low, high)


def raw_bounds(codes, plane, group_lanes):
    a, b = divmod(plane, 4)
    gains = [y * x for y, x in product(BT[a], BT[b])]
    return max(interval_sum(gains, extents(codes[start:start + group_lanes]))
               for start in range(0, len(codes), group_lanes))


def vertical_stage(codes, axis):
    return [[sum(BT[axis][y] * row[4 * y + x] for y in range(4)) for x in range(4)]
            for row in codes]


def observed(codes, group_lanes):
    live = live_planes(READOUTS["horizontal"])
    stages = [vertical_stage(codes, axis) for axis in range(4)]
    results = {}
    for plane in live:
        a, b = divmod(plane, 4)
        vertical = stages[a]
        prepared = [sum(w * v for w, v in zip(BT[b], row, strict=True)) for row in vertical]
        bounds = {
            "whole": raw_bounds(codes, plane, len(codes)),
            "raw32": raw_bounds(codes, plane, group_lanes),
            "vertical32": max(interval_sum(BT[b], extents(vertical[start:start + group_lanes]))
                              for start in range(0, len(codes), group_lanes)),
            "peak": max(map(abs, prepared)),
        }
        assert bounds["whole"] >= bounds["raw32"] >= bounds["vertical32"] >= bounds["peak"]
        results[str(plane)] = dict(bounds, bf16_exact=all(map(bf16_integer, prepared)))
    return results


def captured(raw, previous, study, model):
    channels = previous["channels"]
    original = [[raw_integer(word) << 15 for word in tile] for tile in source_arrays(raw[:channels * 8])]
    codes, step = common_quantize(original, model["common_source_bits"], model["unit_exponent"])
    assert step == previous["step"]
    planes = observed(codes, study["block_lanes"])
    for plane, record in planes.items():
        assert record["peak"] == previous["peak"][plane]
        assert record["bf16_exact"] == previous["bf16_exact"][plane]
    return dict(key=previous["key"], channels=channels, family=previous["family"], planes=planes,
                step=step, common_source_passes=previous["error"] * model["tolerance_denominator"] <= previous["amplitude"])


def observer_cost(policy, channels, study):
    values = study["observation_values_per_tick"]
    groups = study["interval_groups_per_tick"]
    if policy == "peak":
        return 0, (12 * channels + values - 1) // values
    if policy == "wide":
        return 0, 0
    extents = 1 if policy == "whole" else (channels + study["block_lanes"] - 1) // study["block_lanes"]
    cost = (16 * channels + values - 1) // values + (12 * extents + groups - 1) // groups
    return (0, cost) if policy == "vertical32" else (cost, 0)


def eligible_masks(setup, group, study):
    policy = setup["policy"]
    return [sorted(int(plane) for plane, stats in row["planes"].items()
                   if policy != "wide" and stats[policy] <= study["int8_limit"]) for row in group]


def make_pattern(setup, group, study, masks=None):
    channels = setup["channels"]
    if setup["mode"] == "direct":
        count = (12 * channels + 255) // 256
        row = dict(plans={"joint": dict(duration=[1] * (2 * count), jobs=[], targets=[count - 1, 2 * count - 1])})
        return [row for _ in group], [[] for _ in group]
    allowed = eligible_masks(setup, group, study)
    if masks is None:
        masks = allowed
    else:
        assert all(set(m).issubset(proven) and len(set(m)) == len(m)
                   for m, proven in zip(masks, allowed, strict=True))
    pattern = []
    for row, narrow in zip(group, masks, strict=True):
        wide = [stats for plane, stats in row["planes"].items() if int(plane) not in narrow]
        assert all(stats["bf16_exact"] for stats in wide)
        selected = set(narrow)
        durations = [1 if j in selected else (channels + 127) // 128 for j in range(16)]
        entry = dict(duration=durations, jobs=[[plane] for plane in narrow], targets=list(range(16)))
        pattern.append(dict(plans={"winograd": entry}))
    return pattern, masks


def compiled(setup, group, spec, link, study, *, masks=None, selector_ticks=0):
    mode = setup["mode"]
    policy = setup["policy"]
    if mode == "direct":
        tail = None
        early, late = 0, 0
    else:
        live = set(live_planes(READOUTS["horizontal"]))
        order = tuple(p for p in plane_order("site_first") if p in live)
        tail = WinogradTail(order=order, slots=14, output_count=2, emit=emit_contrast)
        early, late = observer_cost(policy, setup["channels"], study)
        if early:
            early += selector_ticks
        else:
            late += selector_ticks
    pattern, masks = make_pattern(setup, group, study, masks)
    program = Program()
    for i in range(spec["tile_count"]):
        compile_tile(program, pattern[i % len(pattern)], mode, study["result_bytes"] // 512, setup["rate"], link,
                     observe_ticks=late, winograd_tail=tail, direct_outputs=2, source_observe_ticks=early)
        program.tile_boundaries.append(len(program.events))
    return program, masks, (early, late)


def settings(study, rates, capture_groups):
    for (cohort, channels), group in capture_groups.items():
        if channels not in study["timed_channels"]:
            continue
        physical = [("direct", "encoded"),
                    *((place, policy) for place, policy in product(study["placements"], study["policies"]))]
        for ri, (mode, policy) in product(study["rate_ids"], physical):
            setup = dict(cohort=cohort, channels=channels, mode=mode, policy=policy,
                         rate=rates[ri], rate_id=ri, result_bytes=study["result_bytes"])
            yield setup, group


def schedule(setup, group, spec, link, study, *, masks=None, selector_ticks=0):
    p, masks, costs = compiled(setup, group, spec, link, study, masks=masks, selector_ticks=selector_ticks)
    ticks = spec["token_ticks"]
    pattern = spec["tiles_per_input_pattern"]
    cycle = solve(p, pattern, ticks)
    lower = max(Fraction(*cycle["relaxed"]), cycle["shared_work"])
    schedules = {}
    for calendar in spec["calendars"]:
        ends, _, _ = evaluate(p, calendar, ticks, lending=True)
        witness = find(p, ends, spec, calendar)
        upper = Fraction(witness["period"], witness["patterns"]) if witness is not None else None
        assert upper is None or lower <= upper
        schedules[calendar] = dict(lower=encode(lower), upper=encode(upper) if upper is not None else None,
                                   witness=witness, final=ends[p.faces[-1][-1]])
    return dict(setup=setup, masks=masks, costs=costs, cycle=cycle, schedules=schedules)


def capture_data(study, model, raw, values):
    return {(cohort, channels): [captured(tile, values[tuple(prior["key"]), prior["family"], channels], study, model)
                                 for tile, prior in saved]
            for (cohort, saved, _), channels in product(raw, model["channels"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arg = parser.parse_args()
    study, model, spec, link, rates, raw, values = cases()
    groups = capture_data(study, model, raw, values)
    timed = [schedule(setup, group, spec, link, study) for setup, group in settings(study, rates, groups)]
    result = dict(captures=[row for group in groups.values() for row in group], timed=timed)
    arg.output.mkdir(parents=True, exist_ok=False)
    (arg.output / "summary.json.gz").write_bytes(gzip.compress(json.dumps(result, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"captured": len(result["captures"]), "timed_graphs": len(timed)}), flush=True)


if __name__ == "__main__":
    main()
