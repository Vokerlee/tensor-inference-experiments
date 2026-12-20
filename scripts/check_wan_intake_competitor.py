"""Audit pre-planner decisions with a fixed competing job on Wan's intake calendar."""

import argparse
from dataclasses import replace
from hashlib import sha256
from heapq import heappop, heappush
import json
from pathlib import Path

from compare_compulsory_graph_cuts import WAN, demand, earliest_slot, releases, wan_jobs
from compare_wan_launch_liveness import separator_floor
from wan_subframe_last_read import CHUNK, INPUT_PORT, Model, Scenario
from wan_window_reader_calendar import VECTOR


PHASES = {"control": (), "early": ((688, 736),), "cut-left": ((1968, 2016),),
          "cut-right": ((2000, 2048),), "tail": ((3504, 3552),)}
SHAPE = Scenario(640, 128, 16 * 1024, 128)
ROUTES = ("direct", "winograd")


class ContendedModel(Model):
    def __init__(self, route, scenario, split, competitor):
        super().__init__(route, scenario, split)
        self.competitor = competitor
        intake = tuple((start, start + CHUNK // INPUT_PORT) for start in self.arrivals)
        self.blocked = tuple(sorted((*intake, *competitor)))
        assert all(end <= begin for (_, end), (begin, _) in zip(self.blocked, self.blocked[1:]))
        self.sinks = {i for i, job in enumerate(self.jobs) if job.receiver}
        self.indices = {job.name: i for i, job in enumerate(self.jobs)}
        self.initial = (0, (0,) * len(self.jobs))
        self.terminal = (len(self.arrivals), self.sizes)

    def options(self, state, time, first=float("inf"), finish=float("inf")):
        admitted, done = state
        next_arrival = self.arrivals[admitted] if admitted < len(self.arrivals) else float("inf")
        if next_arrival != float("inf"):
            end, peak = self.intake(admitted, done, self.live(*state))
            if peak <= self.scenario.capacity and end <= finish:
                yield (admitted + 1, done), time, end, None, peak, 0, 0
        for after, unblocked_end, action, peak, feedback, programs in self.choices(
                state, time, dispatch_only=True):
            duration = unblocked_end - time
            start = earliest_slot(time, duration, self.competitor)
            end = start + duration
            if end > min(finish, next_arrival):
                continue
            if end > first and not any(done[i] for i in self.sinks):
                continue
            yield after, start, end, action, peak, feedback, programs

    def search(self, first=float("inf"), finish=float("inf")):
        times = {self.initial: 0}
        predecessors = {}
        frontier = [(0, self.initial)]
        while frontier:
            tick, state = heappop(frontier)
            if times[state] != tick:
                continue
            if state == self.terminal:
                return self.check(times, predecessors)
            for after, start, end, action, peak, feedback, programs in self.options(
                    state, tick, first, finish):
                if end >= times.get(after, float("inf")):
                    continue
                times[after] = end
                predecessors[after] = state, start, end, action, peak, feedback, programs
                heappush(frontier, (end, after))
        return dict(feasible=False, states=len(times))

    def fixed_order(self, job_order):
        times = {self.initial: 0}
        predecessors = {}
        state = self.initial
        offset = 0
        while state != self.terminal:
            next_job = job_order[offset] if offset < len(job_order) else None
            options = list(self.options(state, times[state]))
            ready = next((option for option in options if next_job is not None and option[3] == next_job), None)
            choice = ready or next((option for option in options if option[3] is None), None)
            if choice is None:
                return dict(feasible=False)
            after, *event = choice
            offset += choice[3] is not None
            predecessors[after] = state, *event
            times[after] = choice[2]
            state = after
        assert offset == len(job_order)
        return self.check(times, predecessors)

    def check(self, times, predecessors):
        result = self.audit(self.initial, self.terminal, predecessors, times, len(times))
        assert not any(start < reserved_end and reserved_start < end
                       for start, end, _, _, _ in result["calendar"]
                       for reserved_start, reserved_end in self.competitor)
        result["first"] = min(end for _, end, name, _, _ in result["calendar"]
                              if name in self.indices and self.indices[name] in self.sinks)
        return result


def frozen_order(model, parent):
    return tuple((model.indices[name], *marks) for _, _, name, marks, _ in parent["calendar"]
                 if name != "intake")


def objections(jobs, earliest, final, first, finish, blocked):
    reasons = [demand(jobs, earliest, dict.fromkeys(final, finish) | {node: min(first, finish)}, blocked)
               for node in final]
    return reasons if all(reasons) else None


def verdict(model, jobs, earliest, final, capacity_floor, parent, targets):
    first, finish = targets
    witness = model.fixed_order(frozen_order(model, parent))
    exclusions = objections(jobs, earliest, final, first, finish, model.blocked)
    screened = "impossible" if exclusions or capacity_floor > model.scenario.capacity else (
        "witness" if witness["feasible"] and witness["first"] <= first and witness["finish"] <= finish
        else "unknown")
    result = model.search(first, finish)
    assert not (screened == "impossible" and result["feasible"])
    assert not (screened == "witness" and not result["feasible"])
    model.live.cache_clear()
    return dict(first=first, finish=finish, screened=screened, exclusions=exclusions,
                exact=result, frozen=witness)


def run(phase):
    source = WAN.read_bytes()
    archive = json.loads(source)
    controls = {(row["route"], item["split"]): item
                for row in archive["results"] if row["scenario"] == vars(SHAPE)
                for item in row["comparison"] if item["feedback"] and not item["programs"]}
    competitor = PHASES[phase]
    outputs = {}
    for route in ROUTES:
        whole = ContendedModel(route, SHAPE, False, competitor)
        control = whole.search()
        assert control["feasible"]
        whole.live.cache_clear()
        if phase == "control":
            for split in (False, True):
                model = ContendedModel(route, SHAPE, split, ())
                check = model.search()
                old = controls[route, split]
                assert all(check[k] == old[k] for k in ("finish", "feedback_bytes", "peak"))
                assert [list(event) for event in check["calendar"]] == old["calendar"]
                model.live.cache_clear()
        outputs[route] = dict(whole=control)
    incumbent = min((v["whole"] for v in outputs.values()), key=lambda x: (x["finish"], x["first"], x["peak"]))
    for route in ROUTES:
        model = ContendedModel(route, SHAPE, True, competitor)
        jobs, _, progress = wan_jobs(model)
        final = tuple(progress[i][-1] for i in sorted(model.sinks))
        earliest = releases(jobs, model.blocked)
        separator = separator_floor(model, blocked=model.blocked)
        case = outputs[route]
        case["separator"] = separator
        case["objectives"] = {}
        first, finish = incumbent["first"], incumbent["finish"]
        for label, budget, targets in (
                ("first", SHAPE.capacity, (first - 1, finish)),
                ("finish", SHAPE.capacity, (first, finish - 1)),
                ("capacity", incumbent["peak"] - VECTOR, (first, finish))):
            trial = ContendedModel(route, replace(SHAPE, capacity=budget), True, competitor)
            case["objectives"][label] = verdict(trial, jobs, earliest, final, separator["bound"],
                                                  controls[route, True], targets)
            case["objectives"][label]["capacity"] = budget
        nominal = next(entry["minimum"] for entry in archive["minima"]
                       if entry["route"] == route and entry["split"] and entry["scenario"] == vars(SHAPE))
        first_nominal = min(end for _, end, name, _, _ in nominal["calendar"] if name.startswith("rms-"))
        case["tight"] = {}
        for words in (0, 1, 2):
            budget = nominal["capacity"] + words * VECTOR
            trial = ContendedModel(route, replace(SHAPE, capacity=budget), True, competitor)
            case["tight"][words] = verdict(trial, jobs, earliest, final, separator["bound"], nominal,
                                              (first_nominal, nominal["finish"]))
            case["tight"][words]["capacity"] = budget
        case["split"] = model.search()
        assert not (case["split"]["feasible"] and case["split"]["peak"] < separator["bound"])
        model.live.cache_clear()
    return dict(phase=phase, competitor=competitor, archive_sha256=sha256(source).hexdigest(),
                incumbent=incumbent, routes=outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.phase), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
