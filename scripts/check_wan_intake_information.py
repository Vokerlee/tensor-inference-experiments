"""Diagnose tight Wan intake failures and replay advance notice of competing work."""

import argparse
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import gzip
import json
from pathlib import Path

from check_wan_intake_competitor import ContendedModel, PHASES, ROUTES, SHAPE


ARCHIVE = Path("reports/statistics/2026-12-20-wan-intake-competitor/result.json.gz")
ABLATIONS = ("physical", "stable", "intakes", "free_feedback", "intakes_free_feedback")


class Relaxation(ContendedModel):
    def __init__(self, route, target, phase, variant, restricted_intake=None):
        super().__init__(route, replace(SHAPE, capacity=65536), True, PHASES[phase])
        self.target = target
        self.variant = variant
        self.restricted_intake = restricted_intake
        self.feedback = variant not in ("free_feedback", "intakes_free_feedback")

    def options(self, state, time, first=float("inf"), finish=float("inf")):
        for option in super().options(state, time, first, finish):
            after, _, _, action, peak, _, _ = option
            if action is None:
                if self.restricted_intake is not None and state[0] != self.restricted_intake:
                    peak = 0
            elif self.variant in ("intakes", "intakes_free_feedback"):
                peak = 0
            elif self.variant == "stable":
                peak = max(self.live(*state), self.live(*after))
            if peak <= self.target:
                yield option


def diagnose(archive):
    outputs = []
    for phase, profile in archive.items():
        for route, data in profile["routes"].items():
            for case in data["tight"].values():
                if case["screened"] != "unknown":
                    continue
                target, first, finish = (case[k] for k in ("capacity", "first", "finish"))
                rows = {}
                for variant in ABLATIONS:
                    model = Relaxation(route, target, phase, variant)
                    rows[variant] = model.search(first, finish)
                    model.live.cache_clear()
                assert rows["physical"]["feasible"] == case["exact"]["feasible"]
                assert all(not rows[a]["feasible"] or rows[b]["feasible"] for a, b in
                           (("physical", "stable"), ("stable", "intakes"),
                            ("physical", "free_feedback"), ("free_feedback", "intakes_free_feedback"),
                            ("intakes", "intakes_free_feedback")))
                isolated = []
                if not rows["intakes_free_feedback"]["feasible"]:
                    for i in range(len(model.arrivals)):
                        only = Relaxation(route, target, phase, "intakes_free_feedback", restricted_intake=i)
                        result = only.search(first, finish)
                        if not result["feasible"]:
                            isolated.append(i)
                        model.live.cache_clear()
                outputs.append(dict(phase=phase, route=route, capacity=target, outcomes=rows,
                                    isolated_intakes=isolated))
    assert len(outputs) == 7
    return outputs


def union(phases):
    ranges = []
    for start, end in sorted(reservation for phase in phases for reservation in PHASES[phase]):
        if ranges and start <= ranges[-1][1]:
            ranges[-1] = ranges[-1][0], max(end, ranges[-1][1])
        else:
            ranges.append((start, end))
    return tuple(ranges)


class Notice:
    def __init__(self, route, capacity, targets, lead):
        self.route = route
        self.scenario = replace(SHAPE, capacity=capacity)
        self.targets = targets
        self.announce = {phase: intervals[0][0] - lead if intervals else float("inf")
                         for phase, intervals in PHASES.items()}
        self.models = {}
        self.paths = {}

    def model(self, phases):
        if phases not in self.models:
            self.models[phases] = ContendedModel(self.route, self.scenario, True, union(phases))
        return self.models[phases]

    def limits(self, phases):
        return tuple(min(self.targets[p][i] for p in phases) for i in (0, 1))

    def information(self, phases, tick):
        pending = []
        outcomes = []
        for phase in phases:
            if self.announce[phase] <= tick:
                outcomes.append((phase,))
            else:
                pending.append(phase)
        if pending:
            outcomes.append(tuple(pending))
        return outcomes

    @lru_cache(maxsize=None)
    def feasible(self, phases, state, tick):
        model = self.model(phases)
        if state == model.terminal:
            return True
        first, finish = self.limits(phases)
        if tick > finish or tick > first and not any(state[1][i] for i in model.sinks):
            return False
        key = phases, state, tick
        outcomes = self.information(phases, tick)
        if len(outcomes) > 1:
            if not all(self.feasible(branch, state, tick) for branch in outcomes):
                return False
            self.paths[key] = "notify", outcomes
            return True

        notice = min((self.announce[p] for p in phases if self.announce[p] > tick), default=float("inf"))
        if len(phases) == 1:
            notice = float("inf")
        for option in model.options(state, tick, first, finish):
            after, start, end, action, _, _, _ = option
            if action is None:
                start = model.arrivals[state[0]]
            if start >= notice:
                continue
            if self.feasible(phases, after, end):
                self.paths[key] = "action", option
                return True
        if notice != float("inf"):
            admitted = state[0]
            arrival = model.arrivals[admitted] if admitted < len(model.arrivals) else float("inf")
            if notice <= arrival and self.feasible(phases, state, notice):
                self.paths[key] = "wait", notice
                return True
        return False

    def witness(self, phases, phase):
        model = self.model((phase,))
        start = state = model.initial
        tick = 0
        times = {start: 0}
        predecessors = {}
        information = []
        while state != model.terminal:
            kind, payload = self.paths[phases, state, tick]
            if kind == "notify":
                phases = next(branch for branch in payload if phase in branch)
                information.append((tick, phases))
            elif kind == "wait":
                tick = payload
            else:
                after, *event = payload
                predecessors[after] = state, *event
                times[after] = tick = event[1]
                state = after
        result = model.check(times, predecessors)
        first, finish = self.targets[phase]
        assert result["first"] <= first and result["finish"] <= finish
        return dict(information=information, **result)

    def verify(self):
        phases = tuple(PHASES)
        independent = {p: self.model((p,)).search(*self.targets[p]) for p in phases}
        assert all(result["feasible"] for result in independent.values())
        feasible = self.feasible(phases, self.model(phases).initial, 0)
        paths = {p: self.witness(phases, p) for p in phases} if feasible else {}
        cache = self.feasible.cache_info()
        self.feasible.cache_clear()
        self.model(phases).live.cache_clear()
        return dict(independent=independent, feasible=feasible, witnesses=paths, states=cache.misses)


def policy_case(route, budget, targets):
    static = Notice(route, budget, targets, 0)
    phases = tuple(PHASES)
    robust = static.model(phases).search(*static.limits(phases))
    static.model(phases).live.cache_clear()
    return dict(targets=targets, static=robust, notices={
        lead: Notice(route, budget, targets, lead).verify() for lead in (0, 16, 48)
    })


def prepare(archive, route):
    rows = {phase: profile["routes"][route]["split"] for phase, profile in archive.items()}
    assert all(row["feasible"] for row in rows.values())
    first, finish, capacity = (max(row[k] for row in rows.values()) for k in ("first", "finish", "peak"))
    return capacity, {
        "common": dict.fromkeys(rows, (first, finish)),
        "phase_specific": {phase: (row["first"], row["finish"]) for phase, row in rows.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("ablation", *ROUTES), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = ARCHIVE.read_bytes()
    archive = json.loads(gzip.decompress(source))
    if args.case == "ablation":
        result = dict(ablations=diagnose(archive))
    else:
        budget, targets = prepare(archive, args.case)
        result = dict(capacity=budget, policies={label: policy_case(args.case, budget, goals)
                                                   for label, goals in targets.items()})
    args.output.write_text(json.dumps(dict(case=args.case, archive_sha256=sha256(source).hexdigest(),
                                           **result), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
