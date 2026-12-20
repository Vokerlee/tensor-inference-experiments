"""Insert one external port request into frozen exact-operation calendars."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
import gzip
from hashlib import sha256
import json
from pathlib import Path

from gradient_addressed_bridge import AddressedBridge, Measured, PANEL, STREAMED, make_calendar, prepare, exact_source
from gradient_streamed_landing import independent_source
from sana_qkv_coupled_transfer import (
    CoupledCalendar, INPUT, MODES, PARENT, REPORTS, RETAINED, TIMED, TILE,
    Shape, build_calendar, coupled_schedule, phased_tail,
)


GRADIENT = REPORTS / "2026-12-20-gradient-addressed-bridge/result.json.gz"
GRADIENT_HANDOFF = REPORTS / "2026-12-20-gradient-argument-handoff/result.json.gz"
SANA = REPORTS / "2026-12-20-sana-qkv-coupled-transfer/result.json.gz"
METRICS = ("final", "first", "skip")


class Capture:
    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        self.trace = started, finished


class GradientControl(Capture, Measured):
    pass


class GradientBridge(Capture, AddressedBridge):
    pass


class SanaBridge(Capture, CoupledCalendar):
    pass


class FrozenService:
    def __init__(self, cal, endpoints, suffix, commit_kinds):
        self.cal = cal
        self.endpoints = endpoints
        self.suffix = suffix
        start, self.finish = cal.trace
        self.duration = [task[1] for task in cal.tasks]
        self.parents = [set(task[3]) for task in cal.tasks]
        domains = defaultdict(list)
        for i, (resource, ticks, _, _) in enumerate(cal.tasks):
            if ticks:
                for port in {resource, *cal.exclusive_accesses.get(i, ())}:
                    domains[port].append(i)
        for ids in domains.values():
            ids.sort(key=start.__getitem__)
            for earlier, later in zip(ids, ids[1:]):
                self.parents[later].add(earlier)
        self.result = domains["result"]
        self.result_starts = [start[i] for i in self.result]
        self.result_ends = [self.finish[i] for i in self.result]
        self.commit = min(start[i] for i, task in enumerate(cal.tasks) if task[2] in commit_kinds)
        self.children = [[] for _ in self.parents]
        for i, parents in enumerate(self.parents):
            for pred in parents:
                self.children[pred].append(i)
        waits = list(map(len, self.parents))
        ready = deque(i for i, n in enumerate(waits) if not n)
        order = []
        while ready:
            i = ready.popleft()
            order.append(i)
            for child in self.children[i]:
                waits[child] -= 1
                if waits[child] == 0:
                    ready.append(child)
        assert len(order) == len(cal.tasks)
        self.order = order
        self.base = self.measure(self.finish)
        assert self.retime() == self.finish
        self.tails = {}
        for metric, nodes in endpoints.items():
            tail = [None] * len(order)
            for i in nodes:
                tail[i] = self.duration[i]
            for i in reversed(order):
                downstream = [tail[j] for j in self.children[i] if tail[j] is not None]
                if downstream:
                    tail[i] = self.duration[i] + max(downstream)
            self.tails[metric] = tail

    def measure(self, finished):
        return {metric: max(finished[i] for i in nodes) + (self.suffix if metric == "final" else 0)
                for metric, nodes in self.endpoints.items()}

    def retime(self, successor=None, inserted_end=0):
        """Independent full-DAG replay of the selected insertion point."""
        finished = [0] * len(self.parents)
        for i in self.order:
            start = max((finished[p] for p in self.parents[i]), default=0)
            if i == successor:
                start = max(start, inserted_end)
            finished[i] = start + self.duration[i]
        return finished

    def projection(self, index, release, duration):
        predecessor_end = self.result_ends[index - 1] if index else 0
        start = max(release, predecessor_end)
        end = start + duration
        successor = self.result[index] if index < len(self.result) else None
        values = {}
        for metric, value in self.base.items():
            tail = self.tails[metric][successor] if successor is not None else None
            values[metric] = max(value, end + tail + (self.suffix if metric == "final" else 0)) if tail is not None else value
        return dict(**values, background_start=start, background_end=end, position=index)

    def verify(self, chosen):
        point = chosen["position"]
        successor = self.result[point] if point < len(self.result) else None
        retimed = self.retime(successor, chosen["background_end"])
        assert all(chosen[key] == value for key, value in self.measure(retimed).items())
        if point:
            assert retimed[self.result[point - 1]] <= chosen["background_start"]
        if successor is not None:
            assert chosen["background_end"] <= retimed[successor] - self.duration[successor]

    def positions(self, release, duration, max_wait):
        # A request already in flight at release is nonpreemptive.
        # At a simultaneous arrival, background service may win the tie.
        first = bisect_left(self.result_starts, release)
        last = bisect_right(self.result_ends, release + max_wait)
        available = [self.projection(i, release, duration) for i in range(first, last + 1)]
        assert available and all(row["background_end"] <= release + max_wait + duration for row in available)
        assert all(r[k] - v <= duration for r in available for k, v in self.base.items())
        return available

    def choose(self, available, deadlines=None):
        def score(row):
            return (*(row[k] for k in METRICS if k in row), row["background_end"])

        if deadlines is not None:
            available = [r for r in available if all(r[k] <= v for k, v in deadlines.items())]
        selected = min(available, key=score, default=None)
        if selected is not None:
            self.verify(selected)
        return selected


def gradient(bridge=10, *, cohort="primary"):
    path = json.loads(gzip.decompress(GRADIENT.read_bytes()))
    parent = next(r for r in path if r["cohort"] == cohort)
    menu = next(p for p in parent["profiles"] if p["result_rate"] == 256 and p["bridge"] == bridge)
    if cohort == "primary":
        rows, _ = exact_source([json.loads(STREAMED.read_bytes())["cohorts"][0]["offset"]])
        source = rows[0]
    else:
        assert cohort == "independent"
        source, _ = independent_source()
    prepared = prepare(source)
    controls = {"packed": menu["controls"]["packed"], "dma": menu["controls"]["dma"], "result": menu["best"]}
    archive = json.loads(gzip.decompress(GRADIENT_HANDOFF.read_bytes()))
    archived = next(row for row in archive["studies"] if
                    (row["cohort"], row["result_rate"], row["dma"], row["lhs_slots"]) == (cohort, 256, 4, 2))
    plans = {}
    milestones = {}
    for mode, old in controls.items():
        handoff = old.get("handoff")
        if handoff is None:
            handoff = next(row["handoff"] for row in archived["cases"]
                           if row["mode"] == mode and row["best"]["completions_sha256"] == old["completions_sha256"])
        def factory(dma, result, rhs):
            if mode == "result":
                return GradientBridge(dma, result, rhs, bridge, len(source[0]) // PANEL, handoff, old["slots"])
            cal = GradientControl(dma, result, rhs)
            cal.lhs_limit = 2
            return cal

        built = []

        def capture(*args):
            cal = factory(*args)
            built.append(cal)
            return cal

        actual = make_calendar(source, prepared, old["traversal"], 4, mode == "packed", old["slots"],
                               old["placement"], result_rate=256, spill_port="result" if mode == "result" else "dma",
                               calendar_type=capture, lhs_slots=2, handoff=handoff)
        for field in ("finish", "first_full_row", "completions_sha256", "peak"):
            assert actual[field] == old[field]
        cal, = built
        starts, finish = cal.trace
        returns = [i for i,t in enumerate(cal.tasks) if t[2] == "gradient_return"]
        kinds = {"retention_capture_read", "retention_encoder_read", "raw_spill_read", "raw_spill", "encode_or_raw"}
        plans[mode] = FrozenService(cal, {"final": returns, "first": [min(returns, key=finish.__getitem__)]}, 0, kinds)
        assert plans[mode].base == dict(final=old["finish"], first=old["first_full_row"])
        if mode == "packed":
            milestones["early_fc2"] = min(starts[i] for i,t in enumerate(cal.tasks) if t[2] == "fc2_result")
            milestones["near_first"] = plans[mode].base["first"] - 128
        if mode == "result":
            milestones["before_late_read"] = max(0, min(starts[i] for i in cal.reloads) - 128)
            milestones["after_first_store"] = min(starts[i] for i in cal.spills) + 1
    return plans, milestones


def sana():
    docs = json.loads(gzip.decompress(SANA.read_bytes()))
    parent = next(p for p in docs if p["ports"] == "wide" and p["bridge"] == 256)
    retained, timed, source, native = (json.loads(p.read_bytes()) for p in (RETAINED, TIMED, INPUT, PARENT))
    profile = next(p for p in timed["results"] if p["ports"] == "wide")
    control = next(row for row in source["results"]["sana"]
                   if row["core_vectors"] == TILE and row["dma_profile"] == "rolling_lhs")
    shape = Shape(**control["shape"])
    tail = phased_tail(shape, native["geometry"], profile)
    parents = next(r for r in retained["profiles"] if r["ports"] == "wide")["candidates"]
    plans = {}
    milestones = {}
    for mode, old in (("dma", parent["best_dma"]), ("result", parent["best_retained"])):
        order, quota, kept = (old[k] for k in ("order", "quota", "retained"))
        layout = next(r for r in parents if (r["order"], r["quota"], r["retained"]) == (order, quota, kept))
        plan = next(r for r in timed["plans"] if r["order"] == order)
        comparison = next(r for r in profile["comparison"] if r["order"] == order)

        def calendar(dma, result, rhs, slots):
            return SanaBridge(dma, result, rhs, slots, 256, shape, tail["panel_group"])

        cal, phase, suffix, actual_kept, base, argument = build_calendar(
            shape, plan, comparison, profile, tail, quota, bool(kept), calendar_type=calendar,
            qkv_route=MODES["one_tile_turn_reuse"], qkv_builder=coupled_schedule)
        cal.result_base = base
        cal.phase_task = phase
        cal.raw_exports = [i for i, (_, _, name, _) in enumerate(cal.tasks) if name == "bridge_raw_store"]
        assert actual_kept == kept and argument == layout["rhs_args"] and base+kept*cal.row_bytes == old["result_bytes"]
        actual = cal.simulate(old["policy"])
        for field in ("finish", "tile_zero", "raw_export", "norm_fence", "completions_sha256"):
            assert actual[field] == old[field]
        endings = [i for i, task in enumerate(cal.tasks) if task[2] == "qkv_store"]
        endpoints = dict(final=endings, first=cal.qkv_tile_writes[0], skip=cal.raw_exports)
        plans[mode] = FrozenService(cal, endpoints, suffix, {"retained_norm_store", "bridge_norm_store"})
        assert plans[mode].base == dict(final=old["export"], first=old["tile_zero"], skip=old["raw_export"])
        if mode == "dma":
            milestones["before_norm_fence"] = actual["norm_fence"] - 4096
            milestones["after_norm_fence"] = actual["norm_fence"] + 1
            milestones["near_first"] = actual["tile_zero"] - 4096
        else:
            milestones["after_first_store"] = cal.trace[0][cal.retained_stores[0]] + 1
    return plans, milestones


def compare(histories, mode, fallback, cutoff):
    """Compare one fixed route with a phase-aware upper reference."""
    legal = {key: [] for key in histories[0]["results"]}
    for history in histories:
        reference = history["results"][fallback][mode]
        for route, outcomes in history["results"].items():
            candidate = outcomes[mode]
            legal[route].append(candidate["final"] if candidate is not None and all(
                candidate[k] <= reference[k] for k in ("first", "skip") if k in reference
            ) else None)
    fixed = min((route for route in legal if None not in legal[route]), key=lambda route: sum(legal[route]))
    choices = [min((v[i], k) for k, v in legal.items() if v[i] is not None) for i in range(len(histories))]
    signal_groups = defaultdict(list)
    for i, history in enumerate(histories):
        signal_groups[history["release"] < cutoff].append(i)
    signal = {}
    for observed, indexes in signal_groups.items():
        route = min((key for key, times in legal.items() if all(times[i] is not None for i in indexes)),
                    key=lambda key: sum(legal[key][i] for i in indexes))
        signal[str(observed)] = dict(route=route, count=len(indexes), sum=sum(legal[route][i] for i in indexes))
    return dict(fixed=fixed, fixed_sum=sum(legal[fixed]), oracle=choices, legal=legal,
                oracle_sum=sum(t for t, _ in choices), free_arrival_bit=signal)


def evaluate(plans, milestones, duration):
    # Every route faces the same release and completion contract. The
    # allowance covers one nonpreemptive in-flight request plus one
    # controlled burst. No future arrival is needed to place this one.
    waiting = duration + max(plan.duration[i] for plan in plans.values() for i in plan.result)
    histories = []
    fallback = "packed" if "packed" in plans else "dma"
    for phase, release in sorted({"entry": 0, **milestones}.items(), key=lambda item: item[1]):
        positions = {mode: plan.positions(release, duration, waiting) for mode, plan in plans.items()}
        incumbent = plans[fallback].choose(positions[fallback])
        deadlines = {k: incumbent[k] for k in ("first", "skip") if k in incumbent}
        results = {}
        for mode, plan in plans.items():
            available = positions[mode]
            plan.verify(available[0])
            reserved = plan.choose(available)
            assert reserved["final"] <= available[0]["final"]
            results[mode] = dict(asap=available[0], reserved=reserved,
                                 protected=plan.choose(available, deadlines))
        histories.append(dict(phase=phase, release=release, deadline=release+waiting+duration, results=results))
    cutoff = min(plan.commit for plan in plans.values())
    decisions = {mode: compare(histories, mode, fallback, cutoff) for mode in ("asap", "reserved", "protected")}
    return dict(duration=duration, max_wait=waiting, cutoff=cutoff,
                plans={k: dict(base=v.base, commit=v.commit) for k, v in plans.items()},
                histories=histories, decisions=decisions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("gradient", "sana"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    function, durations, path = (gradient, (128, 256, 512), GRADIENT) if args.cohort == "gradient" else (sana, (8192,), SANA)
    plans, milestones = function()
    evidence = [evaluate(plans, milestones, duration) for duration in durations]
    args.output.write_text(json.dumps(dict(cohort=args.cohort, parent=sha256(path.read_bytes()).hexdigest(),
                                          cases=evidence), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
