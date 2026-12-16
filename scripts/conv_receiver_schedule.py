"""Time matched convolution plans under receiver-specific precision contracts."""

import argparse
from dataclasses import replace
from fractions import Fraction
import gzip
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from conv_credit_cycle_bound import encode, solve
from conv_lend_link_slots import evaluate
from conv_lend_period_witness import find
from conv_link_event_program import Program, compile_tile


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-receiver-schedule-20261216/protocol.json"


def frozen(path, digest):
    data = (ROOT / path).read_bytes()
    assert sha256(data).hexdigest() == digest
    return data


def inputs():
    spec = json.loads(PROTOCOL.read_bytes())
    link = json.loads(frozen(spec["link_protocol"], spec["link_sha256"]))
    model = json.loads(frozen(spec["rate_protocol"], spec["rate_sha256"]))
    payload = frozen(spec["numerical_archive"], spec["numerical_sha256"])
    with ZipFile(io.BytesIO(payload)) as archive:
        numerical = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    cohorts = {}
    for label, family in spec["cohorts"]:
        candidates = sorted((row for row in numerical["cases"]
                             if row["bits"] == spec["width"] and row["key"][0] == label
                             and row["family"] == family), key=lambda row: row["key"])
        n = spec["tiles_per_input_pattern"]
        assert len(candidates) >= n
        cohorts[label, family] = candidates[:n]
    rates = [tuple(value if j == 2 else value * spec["modeled_time_scale"] for j, value in enumerate(rate))
             for rate in model["rates"]]
    return spec, link, rates, cohorts


def programs():
    spec, link, rates, cohorts = inputs()
    for (cohort, group), rate, capacity, scope, mode, policy in product(
        cohorts.items(), rates, link["result_bytes"], spec["receivers"], spec["modes"], spec["policies"]
    ):
        setup = dict(cohort=cohort, rate=rate, result_bytes=capacity, receiver=scope, mode=mode, policy=policy)
        yield setup, group, spec, link


def plan(row, scope, mode, policy, denominator, prefix=None):
    path = "im2col" if mode == "direct" else "winograd"
    native = row[path]
    numerical_field = 2 if policy == "realized" else 1
    eligible = [i for i, stage in enumerate(native["stages"])
                if stage[scope][numerical_field] * denominator <= row["amplitude"]]
    if prefix is None:
        prefix = 0 if policy == "wide" else max(eligible)
    assert prefix in eligible
    return packet_plan(mode, native["order"][:prefix])


def packet_plan(mode, selected):
    count = 36 if mode == "direct" else 16
    targets = list(range(8, count, 9)) if mode == "direct" else list(range(count))
    selected = sorted(selected)
    chosen = set(selected)
    assert len(chosen) == len(selected) and all(0 <= j < count for j in selected)
    result = dict(duration=[1 if j in chosen else 2 for j in range(count)],
                  jobs=[[j] for j in selected], targets=targets)
    return dict(plans={"joint" if mode == "direct" else "winograd": result}), selected


def downstream(program, reservation, faces, mode, scope, duration):
    # Local reconstruction's first return token writes into the reserved
    # receiver input buffer. Other paths hand off through their spatial
    # vector event, after the return and any external inverse.
    for face in faces:
        target = face
        if mode == "local":
            (target,) = [parent for parent, _ in program.events[face].parents
                         if program.events[parent].kind == "R"]
        event = program.events[target]
        program.events[target] = replace(event, parents=event.parents + ((reservation, 0),))
    reads = [(face,) for face in faces] if scope == "relu" else list(zip(faces[::2], faces[1::2], strict=True))
    return tuple(program.add("consumer", duration, parents, server="consumer") for parents in reads)


def compile_program(setup, group, spec, link, prefixes=None, *, masks=None):
    mode, policy, scope = (setup[key] for key in ("mode", "policy", "receiver"))
    if masks is None:
        if prefixes is None:
            prefixes = [None] * len(group)
        pattern = [plan(row, scope, mode, policy, spec["tolerance_denominator"], prefix)
                   for row, prefix in zip(group, prefixes, strict=True)]
    else:
        assert prefixes is None and len(masks) == len(group)
        pattern = [packet_plan(mode, mask) for mask in masks]
    p = Program()
    leases = []
    observer = 0
    if policy == "charged":
        observer = len(next(iter(pattern[0][0]["plans"].values()))["duration"]) * spec["observer_ticks_per_packet"]
    for i in range(spec["tile_count"]):
        row, _ = pattern[i % len(pattern)]
        slots = spec["downstream_reservations"]
        earlier = (leases[i - slots][1],) if i >= slots else ()
        reservation = p.add("receiver_reserve", 0, earlier)
        compile_tile(p, row, mode, setup["result_bytes"] // 512, setup["rate"], link, observe_ticks=observer)
        p.faces[-1] = downstream(p, reservation, p.faces[-1], mode, scope, spec["downstream_operation_ticks"])
        leases.append((reservation, p.faces[-1][-1]))
        p.tile_boundaries.append(len(p.events))
    return p, leases, [indices for _, indices in pattern]


def evaluate_program(setup, group, spec, link):
    p, _, selected = compile_program(setup, group, spec, link)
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
        schedules[calendar] = dict(lower=encode(lower), upper=None if upper is None else encode(upper),
                                   last=ends[p.faces[-1][-1]], witness=witness)
    tiles = [[row["key"], row["family"]] for row in group]
    return dict(setup=setup, tiles=tiles, selected=selected, bound=cycle, schedules=schedules)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arg = parser.parse_args()
    cases = [evaluate_program(setup, group, spec, link) for setup, group, spec, link in programs()]
    arg.output.mkdir(parents=True, exist_ok=False)
    (arg.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps({"cases": cases}, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"programs": len(cases)}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
