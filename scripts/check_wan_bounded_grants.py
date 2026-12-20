"""Price optional preemption of a competing Wan SRAM grant at a beat boundary."""

import argparse
from dataclasses import replace
from hashlib import sha256
from heapq import heappop, heappush
import json
from pathlib import Path

from check_wan_intake_competitor import ContendedModel, ROUTES, SHAPE, VECTOR, WAN


WINDOWS = {"intake": (1968, 2128), "return": (3504, 3616)}
PAYLOAD_TICKS = 48
SETUP = 2


class GrantSearch:
    """Find a static joint order with the same intake, buffers and matrix work."""

    def __init__(self, model, contract, quanta, setup=SETUP):
        self.model = model
        self.contract = contract
        self.quanta = quanta
        self.setup = setup
        assert not quanta or sum(quanta) == PAYLOAD_TICKS

    def options(self, state, time, first, final):
        ready, paid = state
        for after, start, end, action, *_ in self.model.options(ready, time, first, final):
            yield (after, paid), start, end, action, False
        if paid < len(self.quanta):
            release, limit = self.contract
            start = max(time, release)
            end = start + self.quanta[paid] + self.setup
            cursor = ready[0]
            next_intake = self.model.arrivals[cursor] if cursor < len(self.model.arrivals) else limit
            if end <= min(next_intake, limit):
                yield (ready, paid + 1), start, end, None, True

    def solve(self, first=float("inf"), final=float("inf")):
        initial = self.model.initial, 0
        terminal = self.model.terminal, len(self.quanta)
        pending = [(0, initial)]
        times = {initial: 0}
        predecessors = {}
        while pending:
            tick, state = heappop(pending)
            if times[state] != tick:
                continue
            if state == terminal:
                return self.audit(initial, terminal, tick, predecessors, len(times), first, final)
            for after, start, end, action, background in self.options(state, tick, first, final):
                if end >= times.get(after, float("inf")):
                    continue
                times[after] = end
                predecessors[after] = state, start, end, action, background
                heappush(pending, (end, after))
        return dict(feasible=False, states=len(times))

    def audit(self, initial, terminal, finish, predecessors, states, first, final):
        grants = []
        order = []
        expected_native = 0
        state = terminal
        while state != initial:
            state, start, end, action, background = predecessors[state]
            if background:
                grants.append((start, end))
            else:
                expected_native = max(expected_native, end)
                if action is not None:
                    order.append(action)
        grants.reverse()
        ordered = tuple(grants)
        release, limit = self.contract
        assert [b - a - self.setup for a, b in grants] == list(self.quanta)
        assert all(release <= a < b <= limit for a, b in grants)
        assert all(b <= a for (_, b), (a, _) in zip(grants, grants[1:]))
        control = ContendedModel(self.model.route, self.model.scenario, self.model.split, ordered)
        witness = control.fixed_order(tuple(reversed(order)))
        assert witness["feasible"] and witness["finish"] <= expected_native
        assert witness["first"] <= first and witness["finish"] <= final
        assert max(witness["finish"], *(end for _, end in grants), 0) == finish
        return dict(**{**witness, "states": states}, grants=grants, joint_finish=finish)


def best_at_capacity(route, contract, budget, first=float("inf"), final=float("inf")):
    scenario = replace(SHAPE, capacity=budget)
    model = ContendedModel(route, scenario, True, ())
    candidates = []
    for quanta in ((PAYLOAD_TICKS,), (PAYLOAD_TICKS // 2,) * 2):
        result = GrantSearch(model, contract, quanta).solve(first, final)
        candidates.append(dict(quanta=quanta, **result))
    model.live.cache_clear()
    return candidates


def run(route, phase):
    source = WAN.read_bytes()
    archived = json.loads(source)
    entry, = (r for r in archived["minima"] if r["route"] == route and r["split"]
              and r["scenario"] == vars(SHAPE))
    nominal = entry["minimum"]
    budget = nominal["capacity"]
    first = min(end for _, end, name, *_ in nominal["calendar"] if name.startswith("rms-"))
    final = nominal["finish"]
    base = GrantSearch(ContendedModel(route, replace(SHAPE, capacity=budget), True, ()), WINDOWS[phase], ()).solve()
    assert (base["first"], base["finish"], base["peak"], base["feedback_bytes"]) == (
        first, final, nominal["peak"], nominal["feedback_bytes"])
    contract = WINDOWS[phase]
    nominal_checks = [dict(capacity=cap, candidates=best_at_capacity(route, contract, cap, first, final))
                      for cap in range(budget, budget + 1_537, VECTOR)]
    ample = best_at_capacity(route, contract, SHAPE.capacity)
    return dict(route=route, phase=phase, source_sha256=sha256(source).hexdigest(),
                targets=dict(first=first, finish=final, capacity=budget), contract=contract, setup=SETUP,
                nominal=nominal_checks, ample=ample)


def setup_sensitivity():
    """Retest the intact Winograd deadlines at its minimum native capacity."""
    source = WAN.read_bytes()
    archived = json.loads(source)
    entry, = (r for r in archived["minima"] if r["route"] == "winograd" and r["split"]
              and r["scenario"] == vars(SHAPE))
    nominal = entry["minimum"]
    budget = nominal["capacity"]
    first = min(end for _, end, name, *_ in nominal["calendar"] if name.startswith("rms-"))
    final = nominal["finish"]
    scenario = replace(SHAPE, capacity=budget)
    model = ContendedModel("winograd", scenario, True, ())
    contract = WINDOWS["intake"]
    quantum = PAYLOAD_TICKS // 2
    checks = [
        dict(setup=setup, **GrantSearch(model, contract, (quantum, quantum), setup).solve(first, final))
        for setup in (8, 9, 16)
    ]
    model.live.cache_clear()
    return dict(capacity=budget, contract=contract, first=first, finish=final, checks=checks,
                source_sha256=sha256(source).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", choices=ROUTES)
    parser.add_argument("--phase", choices=WINDOWS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--setup-sensitivity", action="store_true")
    args = parser.parse_args()
    if not args.setup_sensitivity and not (args.route and args.phase):
        parser.error("provide both --route and --phase or use --setup-sensitivity")
    result = setup_sensitivity() if args.setup_sensitivity else run(args.route, args.phase)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
