"""Price separate raw and prepared storage without dropping operand traffic."""

import argparse
from fractions import Fraction
import gzip
import io
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from conv_budgeted_width_dispatch import PROTOCOL as DISPATCH_PROTOCOL
from conv_budgeted_width_dispatch import inputs as dispatch_inputs
from conv_causal_width import make_pattern, observer_cost
from conv_credit_cycle_bound import encode, solve
from conv_fused_contrast import READOUTS, emit_contrast, live_planes
from conv_lend_link_slots import evaluate
from conv_lend_period_witness import find
from conv_link_event_program import PreparedStore, Program, WinogradTail, compile_tile
from conv_receiver_schedule import ROOT, frozen
from conv_supported_release_service import plane_order


PROTOCOL = ROOT / "data/conv-prepared-residency-20261216/protocol.json"


def cases():
    study = json.loads(PROTOCOL.read_bytes())
    frozen(DISPATCH_PROTOCOL.relative_to(ROOT), study["dispatch_protocol_sha256"])
    payload = frozen(study["dispatch_archive"], study["dispatch_sha256"])
    with ZipFile(io.BytesIO(payload)) as archive:
        prior = json.loads(gzip.decompress(archive.read("summary.json.gz")))
        verified = json.loads(archive.read("audit.json"))
    dispatch, guard, spec, link, rates, groups, _ = dispatch_inputs()
    controls = {}
    for entry in prior["timed"]:
        setup = entry["setup"]
        if (setup["channels"], setup["rate_id"], setup["mode"], setup["policy"], entry["selector"]) == (
            study["channels"], study["rate_id"], study["mode"], "peak", "quota"
        ):
            controls[tuple(setup["cohort"])] = (entry["allowed"], entry["masks"])
    baselines = [entry for entry in verified["details"]
                 if (entry["setup"]["channels"], entry["setup"]["rate_id"], entry["setup"]["mode"],
                     entry["setup"]["policy"], entry["selector"]) == (
                     study["channels"], study["rate_id"], study["mode"], "peak", "quota")]
    assert len(controls) == len(baselines) == 2
    return study, dispatch, guard, spec, link, rates[study["rate_id"]], groups, controls, baselines


def settings(study, rate, groups, controls):
    for (cohort, (allowed, quota)), (raw_slots, prepared_slots), port, release, policy in product(
        controls.items(), study["slots"], study["port_bytes_per_tick"], study["releases"], study["policies"]
    ):
        setup = dict(cohort=cohort, channels=study["channels"], mode=study["mode"], rate=rate,
                     result_bytes=study["result_bytes"], raw_slots=raw_slots, prepared_slots=prepared_slots,
                     port=port, release=release, policy=policy)
        yield setup, groups[cohort, study["channels"]], allowed, quota


def traffic_and_store(setup, live):
    channels = setup["channels"]
    port = setup["port"]
    prepared_bytes = live * channels * 2
    wide_read = min(128, channels) * 2
    narrow_read = channels * 2
    return PreparedStore(setup["prepared_slots"], (prepared_bytes + port - 1) // port,
                         (wide_read + port - 1) // port, (narrow_read + port - 1) // port,
                         setup["release"] == "split"), dict(raw=channels * 16, prepared=prepared_bytes,
                                                            wide_read=wide_read, narrow_read=narrow_read)


def compiled(setup, group, allowed, quota, study, dispatch, guard, spec, link):
    mode, variant = setup["mode"], setup["policy"]
    narrow = variant != "wide"
    live = set(live_planes(READOUTS["horizontal"]))
    order = tuple(p for p in plane_order("site_first") if p in live)
    tail = WinogradTail(order=order, slots=14, output_count=2, emit=emit_contrast)
    store, traffic = traffic_and_store(setup, len(order))
    masks = [[] for _ in group]
    late = 0
    policy = "wide"
    if narrow:
        policy = "peak"
        masks = quota if variant.startswith("quota_") else allowed
        _, original = observer_cost(policy, setup["channels"], guard)
        late = study["inline_peak_ticks"] if variant.endswith("_inline") else original
        if variant.startswith("quota_"):
            late += dispatch["selector_ticks"]["quota"]
    pattern, masks = make_pattern(setup | {"policy": policy}, group, guard, masks)
    program = Program()
    limits = link | {"raw_slots": setup["raw_slots"]}
    for i in range(spec["tile_count"]):
        compile_tile(program, pattern[i % len(pattern)], mode, setup["result_bytes"] // 512, setup["rate"], limits,
                     observe_ticks=late, winograd_tail=tail, prepared_store=store)
        program.tile_boundaries.append(len(program.events))
    return program, masks, late, traffic


def run(setup, group, allowed, quota, study, dispatch, guard, spec, link):
    p, masks, late, traffic = compiled(setup, group, allowed, quota, study, dispatch, guard, spec, link)
    ticks = spec["token_ticks"]
    cycle = solve(p, spec["tiles_per_input_pattern"], ticks)
    lower = max(Fraction(*cycle["relaxed"]), cycle["shared_work"])
    schedules = {}
    for calendar in spec["calendars"]:
        ends, _, _ = evaluate(p, calendar, ticks, lending=True)
        witness = find(p, ends, spec, calendar)
        upper = Fraction(witness["period"], witness["patterns"]) if witness is not None else None
        assert upper is None or lower <= upper
        schedules[calendar] = dict(lower=encode(lower), upper=encode(upper) if upper is not None else None,
                                   witness=witness, final=ends[p.faces[-1][-1]])
    return dict(setup=setup, masks=masks, late=late, traffic=traffic, cycle=cycle, schedules=schedules)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arg = parser.parse_args()
    study, dispatch, guard, spec, link, rate, groups, controls, baselines = cases()
    data = [run(setup, group, allowed, quota, study, dispatch, guard, spec, link)
            for setup, group, allowed, quota in settings(study, rate, groups, controls)]
    arg.output.mkdir(parents=True, exist_ok=False)
    (arg.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps({"cases": data}, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"graphs": len(data), "previous_controls": len(baselines)}), flush=True)


if __name__ == "__main__":
    main()
