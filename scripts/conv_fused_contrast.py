"""Compile a receiver projection into the Winograd inverse and plane schedule."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
import gzip
import io
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from conv_budgeted_issues import blocks, round_group, weights
from conv_credit_cycle_bound import encode, solve
from conv_lend_link_slots import evaluate
from conv_lend_period_witness import find
from conv_link_event_program import Program, WinogradTail, compile_tile
from conv_receiver_energy import PROTOCOL as ENERGY_PROTOCOL
from conv_receiver_energy import dot, inputs as energy_inputs
from conv_receiver_schedule import PROTOCOL as SCHEDULE_PROTOCOL
from conv_receiver_schedule import ROOT, compile_program, frozen, inputs as schedule_inputs, packet_plan
from conv_supported_release_service import plane_order
from lowbit_convolution_vector_contract import AT


PROTOCOL = ROOT / "data/conv-fused-contrast-20261216/protocol.json"
READOUTS = {
    "horizontal": ((1, -1, 0, 0), (0, 0, 1, -1)),
    "vertical": ((1, 0, -1, 0), (0, 1, 0, -1)),
    "single": ((1, 0, 0, 0),),
}
READOUTS["horizontal_plus_first"] = READOUTS["horizontal"] + READOUTS["single"]
READOUTS["horizontal_plus_fanout"] = READOUTS["horizontal_plus_first"] + ((0, 0, 1, 0),)


def projection(queries):
    inverse = [[AT[y][a] * AT[x][b] for a, b in product(range(4), repeat=2)]
               for y, x in product(range(2), repeat=2)]
    return [[dot(q, column) for column in zip(*inverse, strict=True)] for q in queries]


def live_planes(queries):
    return [j for j, column in enumerate(zip(*projection(queries), strict=True)) if any(column)]


def inputs():
    study = json.loads(PROTOCOL.read_bytes())
    frozen(SCHEDULE_PROTOCOL.relative_to(ROOT), study["schedule_protocol_sha256"])
    frozen(ENERGY_PROTOCOL.relative_to(ROOT), study["energy_protocol_sha256"])
    spec, link, rates, cohorts = schedule_inputs()
    _, source, named, captures = energy_inputs()
    with ZipFile(io.BytesIO(frozen(study["subset_archive"], study["subset_sha256"]))) as archive:
        subset = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    records = {tuple(case["setup"]["cohort"]): case for case in subset["cases"]
               if case["setup"]["receiver"] == "contrast" and case["setup"]["mode"] in ("external", "local")}
    by_id = {(tuple(row["key"]), row["family"], row["bits"], row["path"]): row for row in named}
    for label, family, source_mode in study["cohorts"]:
        cohort = (label, family)
        record = records[cohort]
        assert record["setup"]["mode"] == source_mode
        candidate = next(row for row in record["tested"] if row["prefixes"] == record["winner"])
        assert [row["key"] for row in cohorts[cohort]] == record["tiles"]
        selected = candidate["selected"]
        raw = [(captures[tuple(row["key"])], by_id[tuple(row["key"]), family, row["bits"], "winograd"])
               for row in cohorts[cohort]]
        yield cohort, selected, raw, cohorts[cohort], source["active_outputs"], spec, link, rates[study["rate_id"]], study


def contrast_graph():
    # Keep plane numbers as leaves and give each vector operation a stable ID.
    graph, heads, releases = {}, [], {}

    def op(name, *parents):
        node = 16 + len(graph)
        graph[node] = name, parents
        return node

    for a in range(4):
        first, second, last = 4 * a, 4 * a + 2, 4 * a + 3
        doubled = op("double", second)
        shift = op("add", first, doubled)
        residual = op("add", shift, last)
        heads.append(residual)
        releases[second] = shift
        releases[last] = residual
    first = op("add", heads[0], heads[1])
    top = op("add", first, heads[2])
    last = op("subtract", heads[1], heads[2])
    bottom = op("subtract", last, heads[3])
    return graph, tuple(heads), (top, bottom), releases


def emit_contrast(program, ready, order, mode, cost, gate):
    graph, heads, outputs, releases = contrast_graph()
    ranks = {plane: rank for rank, plane in enumerate(order)}
    for task, (_, parents) in graph.items():
        ranks[task] = max(ranks[p] for p in parents)
    ranks[outputs[1]] = max(ranks[outputs[0]], ranks[outputs[1]])
    events = dict(ready)
    for task in sorted(graph, key=lambda node: (ranks[node], node)):
        _, parents = graph[task]
        events[task] = program.add("vector", cost, [events[p] for p in parents], server="vector")
    out = [events[task] for task in outputs]
    if mode == "local":
        out = [program.return_vector(node) for node in out]
    # The first plane slot of each row is updated in place until the
    # last read of its horizontal result. The two outputs have new slots.
    retired = dict(ready)
    retired.update({plane: events[node] for plane, node in releases.items()})
    for a, h in enumerate(heads):
        consumers = [events[node] for node, (_, parents) in graph.items() if h in parents]
        retired[4 * a] = max(consumers)
    program.release(gate, [*(retired[plane] for plane in order), *out])
    return out


def compile_fused(setup, selected, spec, link, variant):
    mode = setup["mode"]
    live = set(live_planes(READOUTS["horizontal"]))
    order = tuple(p for p in plane_order("site_first") if variant == "fused_keep" or p in live)
    tail = WinogradTail(order=order, slots=len(order) + 2, output_count=2, emit=emit_contrast)
    narrow = variant != "fused_prune_wide"
    observer = 16 * spec["observer_ticks_per_packet"] if narrow else 0
    masks = [sorted(set(mask).intersection(order)) for mask in selected] if narrow else [[], [], [], []]
    pattern = [packet_plan(mode, mask)[0] for mask in masks]
    program = Program()
    for i in range(spec["tile_count"]):
        row = pattern[i % len(pattern)]
        compile_tile(program, row, mode, setup["result_bytes"] // 512, setup["rate"], link,
                     observe_ticks=observer, winograd_tail=tail)
        program.tile_boundaries.append(len(program.events))
    return program, masks


def compile_variant(setup, selected, group, spec, link, variant):
    if variant in ("full_narrow", "full_wide"):
        if variant == "full_wide":
            setup = setup | {"policy": "wide"}
            selected = [[], [], [], []]
        program, downstream, mask = compile_program(setup, group, spec, link, masks=selected)
        return program, downstream, mask
    program, masks = compile_fused(setup, selected, spec, link, variant)
    return program, [], masks


def schedule(setup, selected, group, spec, link, variant):
    program, _, masks = compile_variant(setup, selected, group, spec, link, variant)
    ticks = spec["token_ticks"]
    pattern = spec["tiles_per_input_pattern"]
    cycle = solve(program, pattern, ticks)
    lower = max(Fraction(*cycle["relaxed"]), cycle["shared_work"])
    schedules = {}
    for calendar in spec["calendars"]:
        ends, _, _ = evaluate(program, calendar, ticks, lending=True)
        witness = find(program, ends, spec, calendar)
        upper = Fraction(witness["period"], witness["patterns"]) if witness is not None else None
        assert upper is None or lower <= upper
        schedules[calendar] = dict(lower=encode(lower), upper=encode(upper) if upper is not None else None,
                                   witness=witness, final=ends[program.faces[-1][-1]])
    return dict(setup=setup, variant=variant, masks=masks, cycle=cycle, schedules=schedules)


@dataclass(frozen=True)
class Value:
    rounded: int
    radius: int = 0


def fp32(value, unit):
    magnitude = abs(value)
    shift = max(magnitude.bit_length() - 24, -149 - unit, 0)
    quantum = 1 << shift
    q, remainder = divmod(magnitude, quantum)
    q += 2 * remainder > quantum or (2 * remainder == quantum and q % 2 == 1)
    result = q * quantum
    assert result.bit_length() - 1 + unit <= 127 or result == 0
    return -result if value < 0 else result


def perform(kind, parents, unit):
    a, *rest = parents
    if kind == "double":
        candidate, inherited = 2 * a.rounded, 2 * a.radius
    else:
        (b,) = rest
        candidate = a.rounded + b.rounded if kind == "add" else a.rounded - b.rounded
        inherited = a.radius + b.radius
    rounded = fp32(candidate, unit)
    return Value(rounded, inherited + abs(candidate - rounded))


def full_fp32(values, unit):
    def axis(a, b, c, d):
        left = perform("add", [perform("add", [a, b], unit), c], unit)
        right = perform("subtract", [perform("subtract", [b, c], unit), d], unit)
        return left, right

    vertical = [axis(*[values[4 * y + x] for y in range(4)]) for x in range(4)]
    spatial = [axis(*row) for row in zip(*vertical, strict=True)]
    return [perform("subtract", pair, unit) for pair in spatial]


def fused_fp32(values, unit):
    graph, _, outputs, _ = contrast_graph()
    state = dict(enumerate(values))
    for node, (op, parents) in graph.items():
        state[node] = perform(op, [state[p] for p in parents], unit)
    return [state[node] for node in outputs]


def numerical(raw, prior, outputs, selected, unit):
    filters = weights(len(raw) // 8, outputs, prior["family"])
    matrices = list(blocks(raw, filters, outputs, "winograd"))
    queries = projection(READOUTS["horizontal"])
    live = live_planes(READOUTS["horizontal"])
    result = {}
    for label, mask in (("wide", []), ("narrow", selected)):
        planes = []
        for j, (row, kernel, _) in enumerate(matrices):
            if j in mask:
                _, delta = round_group(row, prior["bits"])
                row = [a + b for a, b in zip(row, delta, strict=True)]
            planes.append([2 * dot(row, k) for k in kernel])
        channels = []
        for column in zip(*planes, strict=True):
            original = [dot(q, column) for q in queries]
            pruned = [sum(q[j] * column[j] for j in live) for q in queries]
            assert original == pruned
            initial = [Value(fp32(v, unit), abs(fp32(v, unit) - v)) for v in column]
            full = full_fp32(initial, unit)
            fused = fused_fp32(initial, unit)
            channels.append(dict(exact=original, full=[[v.rounded, v.radius] for v in full],
                                 fused=[[v.rounded, v.radius] for v in fused]))
        result[label] = channels
    return dict(key=prior["key"], family=prior["family"], amplitude=prior["amplitude"], channels=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arg = parser.parse_args()
    numeric, timed = [], []
    for cohort, selected, raw, group, outputs, spec, link, rate, study in inputs():
        numeric.extend(numerical(data, prior, outputs, mask, study["unit_exponent"])
                       for (data, prior), mask in zip(raw, selected, strict=True))
        for mode, capacity, variant in product(("external", "local"), link["result_bytes"], study["variants"]):
            setup = dict(cohort=cohort, rate=rate, result_bytes=capacity, receiver="contrast", mode=mode, policy="charged")
            timed.append(schedule(setup, selected, group, spec, link, variant))
    report = dict(planes={key: live_planes(q) for key, q in READOUTS.items()}, numeric=numeric, timed=timed)
    arg.output.mkdir(parents=True, exist_ok=False)
    (arg.output / "summary.json.gz").write_bytes(gzip.compress(json.dumps(report, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"numerical_tiles": len(numeric), "timed_graphs": len(timed)}), flush=True)


if __name__ == "__main__":
    main()
