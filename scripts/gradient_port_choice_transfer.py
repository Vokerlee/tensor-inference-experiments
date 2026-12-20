"""Freeze layout choice before reoptimizing the held exact-gradient port profile."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
import gzip
import json
from pathlib import Path

from check_transfer_insertion_windows import RecordSchedules, build_graph, service_order
from gradient_addressed_bridge import (
    CAPACITY, PARENT, RAW_BYTES, ROOT, ROWS, STREAMED, AddressedBridge, Measured, MeasuredResult,
    exact_source, independent_source, make_calendar, prepare,
)
from gradient_streamed_landing import ARENA, PANEL, PRIORITIES, RHS_BYTES
from graph_route_decision import Contract, Witness, select


RESULT_RATE = 64
MEMORY_PORTS = {"argument", "local", "result", "move", "dma"}
CAPACITIES = {"activation": ARENA, "argument": CAPACITY, "result": CAPACITY}
COHORTS = ("primary", "independent")


class PackedCalendar(RecordSchedules, Measured):
    pass


class StagedCalendar(RecordSchedules, MeasuredResult):
    pass


class DirectCalendar(RecordSchedules, AddressedBridge):
    pass


@dataclass(frozen=True, order=True)
class Recipe:
    mode: str
    handoff: str
    traversal: str
    slots: int
    placement: str

    def key(self):
        return (self.mode, self.handoff, self.traversal, self.slots, self.placement)


def menu():
    archived = json.loads(gzip.decompress(PARENT.read_bytes()))
    anchor = next(row for row in archived["studies"] if
                  (row["cohort"], row["result_rate"], row["dma"], row["lhs_slots"]) == ("primary", 256, 4, 2))
    choices = set()
    for group in anchor["cases"]:
        mode, handoff = group["mode"], group["handoff"]
        for row in group["rows"]:
            traversal, slots, placement = (row[k] for k in ("traversal", "slots", "placement"))
            choices.add(Recipe(mode, handoff, traversal, slots, placement))
            if mode == "result" and traversal == "K-major" and handoff in ("captured", "relayed"):
                choices.add(Recipe("addressed", handoff, traversal, slots, placement))
    return sorted(choices), archived


def inputs(cohort, archive):
    if cohort == "primary":
        rows, evidence = exact_source([json.loads(STREAMED.read_bytes())["cohorts"][0]["offset"]])
        assert evidence == archive["capture"]
        return rows[0]
    source, evidence = independent_source()
    assert evidence == archive["transfer"]
    return source


def graph(source, prepared, recipe, rate, bridge, *, schedule=False):
    mode = recipe.mode
    calendars = []
    panels = len(source[0]) // PANEL

    def factory(dma, result, rhs):
        if mode == "addressed":
            cal = DirectCalendar(dma, result, rhs, bridge, panels, recipe.handoff, recipe.slots)
        elif mode == "result":
            cal = StagedCalendar(dma, result, rhs, ("local", "local"), 16, 2, share_result=True)
        else:
            cal = PackedCalendar(dma, result, rhs)
        cal.lhs_limit = 2
        calendars.append(cal)
        return cal

    info = make_calendar(source, prepared, recipe.traversal, 4, mode == "packed",
                         recipe.slots, recipe.placement, result_rate=rate,
                         spill_port="result" if mode in ("addressed", "result") else "dma",
                         calendar_type=factory, lhs_slots=2, handoff=recipe.handoff,
                         policies=PRIORITIES if schedule else ())
    cal, = calendars
    argument = RHS_BYTES * (panels + 2) + RAW_BYTES * (2 + int(recipe.handoff.startswith("relayed")))
    result = (2 * ROWS * PANEL + panels * PANEL * PANEL) * 4
    if mode in ("addressed", "result"):
        result += RAW_BYTES * info["spill_count"]
    peak = dict(activation=info["peak"], argument=argument, result=result)
    return cal, peak


def witness(key, cal, peak, end):
    transferred = sum(amount for task, amount in zip(cal.tasks, cal.task_bytes, strict=True)
                      if task[0] in MEMORY_PORTS and task[1])
    return Witness(
        key, peak, dict(
            final=max(end),
            forward=max(end[i] for i, t in enumerate(cal.tasks) if t[2] == "fc2_result"),
            first_gradient=min(end[i] for i, t in enumerate(cal.tasks) if t[2] == "row_ready"),
        ), quality_tick=0, bytes=transferred,
    )


def retime(anchor, cal, peak, key, policy):
    if len(anchor.tasks) != len(cal.tasks):
        return None
    # Match the generated occurrences, predecessor identity and held ports.
    # A changed packet size may change duration but may not silently change the trace.
    for i, (a, b) in enumerate(zip(anchor.tasks, cal.tasks, strict=True)):
        if (a[0], a[2:], bool(a[1]), anchor.exclusive_accesses.get(i)) != (
                b[0], b[2:], bool(b[1]), cal.exclusive_accesses.get(i)):
            return None
    lanes = service_order(anchor.tasks, anchor.traces[policy][0], anchor.exclusive_accesses)
    timed = build_graph(cal.tasks, lanes)
    if timed is None:
        return None
    ends = timed["end"]
    starts = [tick - t[1] for tick, t in zip(ends, cal.tasks, strict=True)]
    work = Counter({port: sum(cal.tasks[i][1] for i in jobs) for port, jobs in lanes.items()})
    for resource, _, _, _ in cal.tasks:
        work.setdefault(resource, 0)
    cal.audit(starts, ends, work)
    return witness(key, cal, peak, ends)


def rank(row):
    return row.outputs["final"], row.outputs["first_gradient"], row.outputs["forward"], row.identity


def forecast(source, prepared, recipes, bridge):
    candidates = []
    for recipe in recipes:
        cal, peak = graph(source, prepared, recipe, RESULT_RATE, bridge)
        for rate in (32, 256):
            old, _ = graph(source, prepared, recipe, rate, bridge, schedule=True)
            for policy in PRIORITIES:
                tested = retime(old, cal, peak, (*recipe.key(), rate, policy), policy)
                if tested:
                    candidates.append(tested)
    memory = Contract(CAPACITIES, {}, 0)
    available = [row for row in candidates if row.resource_eligible(memory)]
    incumbent = min((row for row in available if row.identity[0] != "addressed"), key=rank)
    deadlines = {name: incumbent.outputs[name] for name in ("forward", "first_gradient")}
    contract = Contract(CAPACITIES, deadlines, 0)
    chosen = select(incumbent, available, contract)
    winners = dict(
        incumbent=incumbent,
        compiled=chosen,
        bytes_only=min(available, key=lambda row: (row.bytes, rank(row))),
        first_gradient_only=min(available, key=lambda row: (row.outputs["first_gradient"], rank(row))),
    )
    return dict(bridge=bridge, tried=len(candidates), deadlines=deadlines,
                choices={name: asdict(value) for name, value in winners.items()})


def verify(frozen, source, prepared, recipes, originals, original_prepared):
    bridge = frozen["bridge"]
    replayed = {}
    memory = Contract(CAPACITIES, {}, 0)
    for name, row in frozen["choices"].items():
        *fields, rate, policy = row["identity"]
        recipe = Recipe(*fields)
        old, _ = graph(originals, original_prepared, recipe, rate, bridge, schedule=True)
        cal, peak = graph(source, prepared, recipe, RESULT_RATE, bridge)
        checked = retime(old, cal, peak, tuple(row["identity"]), policy)
        replayed[name] = asdict(checked) if checked and checked.resource_eligible(memory) else None

    # An independently rebuilt fallback may be needed after rejecting an
    # incompatible imported trace. Its deadline is the protected reference.
    static = []
    for recipe in recipes:
        cal, peak = graph(source, prepared, recipe, RESULT_RATE, bridge, schedule=True)
        for priority, (_, ends) in cal.traces.items():
            row = witness((*recipe.key(), priority), cal, peak, ends)
            if row.resource_eligible(memory):
                static.append(row)

    incumbent = min((row for row in static if row.identity[0] != "addressed"), key=rank)
    deadlines = {name: incumbent.outputs[name] for name in ("forward", "first_gradient")}
    contract = Contract(CAPACITIES, deadlines, 0)
    choice = replayed["compiled"]
    chosen = select(incumbent, [] if choice is None else [Witness(**choice)], contract)
    exact = select(incumbent, static, contract)
    return dict(bridge=bridge, forecasts=frozen["choices"],
                replayed=replayed, incumbent=asdict(incumbent), chosen=asdict(chosen),
                best_static=asdict(exact), verified=len(static))


def protected_calibration():
    evidence = ROOT / "reports/statistics/2026-12-20-attention-common-panel-prefetch/split-refusal.json"
    archived = json.loads(evidence.read_bytes())
    common = archived["relaxations"]["common"]["schedule"]
    speculative = archived["relaxations"]["speculative"]["schedule"]
    baseline = archived["new_static"]["outcome"]
    deadline = archived["deadline"]
    # The paid observation arrives at 130. The speculative panel
    # already occupies the link from 33 to 161.
    contract = Contract({"main": 4096, "tail": 64}, {"refusal": deadline}, 161)
    incumbent = Witness(("static",), {"main": baseline[1], "tail": 64},
                        {"final": deadline, "refusal": deadline}, 0, 0)
    candidate = Witness(("divergent_prefetch",), {"main": max(x[1] for x in speculative[:2]), "tail": 64},
                        {"final": speculative[0][0], "refusal": speculative[1][0]}, archived["observation"], 0)
    common_only = Witness(("common_prefetch",), {"main": max(x[1] for x in common[:2]), "tail": 64},
                          {"final": common[0][0], "refusal": common[1][0]}, archived["observation"], 0)
    late_disclosure = replace(candidate, quality_tick=162)
    assert select(incumbent, [candidate, common_only, late_disclosure], contract) == candidate
    assert select(incumbent, [common_only, late_disclosure], contract) == incumbent
    return dict(control=asdict(incumbent), eligible=asdict(candidate),
                late_refusal=asdict(common_only), late_disclosure=asdict(late_disclosure),
                contract=asdict(contract))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=COHORTS, default="primary")
    parser.add_argument("--forecast", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    recipes, archive = menu()
    originals = inputs("primary", archive)
    original_prepared = prepare(originals)
    if args.forecast is None:
        cases = [forecast(originals, original_prepared, recipes, width) for width in (8, 16)]
    else:
        source = inputs(args.cohort, archive)
        prepared = prepare(source)
        cases = [verify(case, source, prepared, recipes, originals, original_prepared)
                 for case in json.loads(args.forecast.read_bytes())["cases"]]
    if args.forecast is not None and args.cohort == "primary":
        assert all(json.dumps(case["forecasts"]) == json.dumps(case["replayed"]) for case in cases)
    record = dict(cohort=args.cohort, target_rate=RESULT_RATE, cases=cases)
    if args.forecast is not None:
        record["calibration"] = protected_calibration()
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
