"""Vary only matrix issue time in matched exact-source convolution graphs."""

import argparse
from copy import copy
from dataclasses import replace
from fractions import Fraction
import gzip
import json
from pathlib import Path

from conv_causal_width import compiled as compile_direct
from conv_credit_cycle_bound import encode, solve
from conv_lend_link_slots import evaluate
from conv_lend_period_witness import find
from conv_prepared_residency import PROTOCOL as PARENT, cases, compiled as compile_winograd


PROTOCOL = PARENT.parents[1] / "conv-matrix-rate-20261216/protocol.json"


def controls():
    settings = json.loads(PROTOCOL.read_bytes())
    study, dispatch, guard, spec, link, rate, groups, masks, _ = cases()
    scale = settings["ticks_per_base_tick"]
    timed = spec | {"token_ticks": scale * spec["token_ticks"]}
    channels = study["channels"]
    raw_bytes = 16 * channels
    raw = settings["winograd_raw_slots"]
    prepared = settings["winograd_prepared_slots"]
    budget = settings["operand_budget_bytes"]
    assert budget == raw * raw_bytes + prepared * 12 * channels * 2
    assert budget % raw_bytes == 0
    assert rate[3] * scale in settings["matrix_issue_ticks"]
    for cohort, (allowed, quota) in masks.items():
        group = groups[cohort, channels]
        base = dict(cohort=list(cohort), channels=channels, rate=rate, result_bytes=study["result_bytes"])
        direct = base | dict(mode="direct", policy="encoded", raw_slots=budget // raw_bytes)
        p, selected, _ = compile_direct(direct, group, spec, link | {"raw_slots": direct["raw_slots"]}, guard)
        yield direct, p, selected, 0, {"raw": raw_bytes}, spec, timed, settings
        for port in settings["prepared_port_bytes_per_tick"]:
            for policy in ("wide", "all_inline"):
                setup = base | dict(mode="local", policy=policy, port=port, release="split",
                                    raw_slots=raw, prepared_slots=prepared)
                p, selected, late, traffic = compile_winograd(setup, group, allowed, quota, study, dispatch,
                                                              guard, spec, link)
                yield setup, p, selected, late, traffic, spec, timed, settings


def retime(program, scale, matrix):
    p = copy(program)
    p.events = [replace(event, duration=matrix if event.kind == "matrix" else event.duration * scale,
                        parents=tuple((node, lag * scale) for node, lag in event.parents))
                for event in program.events]
    return p


def sample(program, spec):
    ticks = spec["token_ticks"]
    cycle = solve(program, spec["tiles_per_input_pattern"], ticks)
    lower = max(Fraction(*cycle["relaxed"]), cycle["shared_work"])
    schedules = {}
    for calendar in spec["calendars"]:
        ends, _, _ = evaluate(program, calendar, ticks, lending=True)
        witness = find(program, ends, spec, calendar)
        upper = Fraction(witness["period"], witness["patterns"]) if witness is not None else None
        assert upper is None or lower <= upper
        schedules[calendar] = dict(upper=None if upper is None else encode(upper), witness=witness,
                                   final=ends[program.faces[-1][-1]])
    return dict(cycle=cycle, schedules=schedules)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    rows = []
    for setup, base, masks, late, traffic, _, timed, settings in controls():
        scale = settings["ticks_per_base_tick"]
        rows.append(dict(setup=setup, masks=masks, late=late, traffic=traffic,
                         samples=[dict(matrix=matrix, **sample(retime(base, scale, matrix), timed))
                                  for matrix in settings["matrix_issue_ticks"]]))
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json.gz").write_bytes(gzip.compress(json.dumps({"cases": rows}).encode(), mtime=0))
    print(json.dumps({"families": len(rows), "graphs": sum(len(row["samples"]) for row in rows)}))


if __name__ == "__main__":
    main()
