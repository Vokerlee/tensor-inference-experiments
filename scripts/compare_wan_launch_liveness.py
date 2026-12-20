"""Separate cut-to-cut compatibility from transient result allocation in Wan."""

import argparse
from collections import deque
from dataclasses import replace
from hashlib import sha256
import heapq
from itertools import combinations
import json
from pathlib import Path

from compare_compulsory_graph_cuts import WAN, closure, demand, releases, wan_jobs
from live_cut_bounds import PROTOCOL as LIVE_PROTOCOL, graph_windows, read_case_file, short_graphs
from wan_subframe_last_read import CHUNK, INPUT_PORT, Model, Scenario
from wan_window_reader_calendar import SCRATCH, VECTOR


VARIANTS = ("physical", "late_write", "stable", "intakes")


class CapacityModel(Model):
    """Reuse the original transition system with explicit storage ablations."""

    def __init__(self, route, scenario, split, variant, feedback=True, limited_at=None):
        self.target = scenario.capacity
        self.variant = variant
        self.limited_at = limited_at
        room = self.target if variant == "physical" else (
            self.target + VECTOR if variant in ("late_write", "stable") else 65536
        )
        super().__init__(route, replace(scenario, capacity=room), split, feedback)

    def needs(self, state, after, action, original):
        if action is None:
            return original if self.limited_at is None or state[0] in self.limited_at else 0
        if self.variant == "physical":
            return original
        if self.variant == "intakes":
            return 0
        before = self.live(*state)
        at_end = self.live(*after)
        if self.variant == "stable":
            return max(before, at_end)
        job, begin, _ = action
        released = self.source_live(*state) - self.source_live(*after)
        return max(before, at_end) if not begin and released >= self.jobs[job].bytes_out else original

    def choices(self, state, time):
        for after, finish, action, peak, feedback, programs in super().choices(state, time):
            if self.needs(state, after, action, peak) <= self.target:
                yield after, finish, action, peak, feedback, programs


def explore(model, witness=False):
    """Follow the exact eligible transitions and report the last reachable intake."""
    initial = (0, (0,) * len(model.jobs))
    goal = (len(model.arrivals), model.sizes)
    time = {initial: 0}
    queue = [(0, initial)]
    parent = {}
    frontier = {}
    min_seen = {}
    while queue:
        tick, state = heapq.heappop(queue)
        if tick != time[state]:
            continue
        admitted = state[0]
        if state == goal:
            break
        if admitted < len(model.arrivals):
            peak = model.live(*state) + CHUNK
            if admitted not in min_seen or peak < min_seen[admitted]["bytes"]:
                active = {job.name: done for job, done in zip(model.jobs, state[1], strict=True) if done}
                min_seen[admitted] = dict(bytes=peak, active=active, earliest=tick)
        for after, finish, action, peak, feedback, programs in model.choices(state, tick):
            if action is None:
                frontier[admitted] = min(frontier.get(admitted, peak), peak)
            if finish < time.get(after, float("inf")):
                time[after] = finish
                if witness:
                    parent[after] = state, tick, finish, action, peak
                heapq.heappush(queue, (finish, after))
    result = dict(feasible=goal in time, states=len(time), reachable_intakes=len(frontier))
    if goal not in time:
        result["first_rejected_intake"] = min_seen[len(frontier)]
    if goal in time:
        result["finish"] = time[goal]
    if goal in time and witness:
        rows = []
        cursor = goal
        while cursor != initial:
            state, start, finish, action, peak = parent[cursor]
            used = model.needs(state, cursor, action, peak)
            assert used <= model.target
            if action is not None and used < peak:
                job, _, _ = action
                dead = [i for i in range(state[0])
                        if model.source_live(i + 1, state[1]) > model.source_live(i, state[1])
                        and model.source_live(i + 1, cursor[1]) == model.source_live(i, cursor[1])]
                rows.append(dict(start=start, finish=finish, job=model.jobs[job].name,
                                 from_bytes=peak, to_bytes=used, released=dead))
            cursor = state
        result["modified_launches"] = list(reversed(rows))
    return result


def scenarios(archive):
    for item in archive["results"]:
        settings = Scenario(**item["scenario"])
        for row in item["comparison"]:
            if row["feedback"] and not row["programs"]:
                yield item["route"], settings, row
    for item in archive["minima"]:
        plan = item["minimum"]
        if plan is not None:
            settings = Scenario(**item["scenario"])
            yield item["route"], replace(settings, capacity=plan["capacity"]), dict(split=item["split"], **plan)


def replay(archive):
    results = []
    observed = set()
    for route, setting, control in scenarios(archive):
        case = (route, setting, control["split"])
        if case in observed:
            continue
        observed.add(case)
        outcomes = {}
        for variant in VARIANTS:
            model = CapacityModel(*case, variant)
            outcomes[variant] = explore(model, witness=variant in ("late_write", "stable"))
            model.live.cache_clear()
            if variant == "physical":
                assert outcomes[variant]["feasible"] == control["feasible"]
                assert outcomes[variant].get("finish") == control.get("finish")
        post = [outcomes[key].get("finish", float("inf")) for key in VARIANTS]
        assert all(x >= y for x, y in zip(post, post[1:]))
        results.append(dict(route=route, scenario=vars(setting), split=control["split"], outcomes=outcomes))
        print(route, setting, control["split"], post, flush=True)
    return results


def minimum_live_separator(outputs, children, forced, missing):
    """Minimum output bytes separating started computations from missing readers."""
    assert forced.isdisjoint(missing)
    size = len(outputs)
    head, tail = 2 * size, 2 * size + 1
    edges = [dict() for _ in range(tail + 1)]
    unlimited = sum(outputs) + 1

    def edge(a, b, weight):
        edges[a][b] = weight
        edges[b].setdefault(a, 0)

    for i, size_bytes in enumerate(outputs):
        edge(2*i, 2*i+1, size_bytes)
        for child in children[i]:
            edge(2*i+1, 2*child, unlimited)
    for i in forced:
        edge(head, 2*i, unlimited)
    for i in missing:
        edge(2*i, tail, unlimited)

    flow = 0
    while True:
        before = {head: None}
        pending = deque([head])
        while pending and tail not in before:
            node = pending.popleft()
            for other, remaining in edges[node].items():
                if remaining > 0 and other not in before:
                    before[other] = node
                    pending.append(other)
        if tail not in before:
            boundary = [i for i in range(len(outputs)) if 2*i in before and 2*i+1 not in before]
            assert flow == sum(outputs[i] for i in boundary)
            return flow, boundary
        child = tail
        path = []
        while before[child] is not None:
            parent = before[child]
            path.append((parent, child))
            child = parent
        increment = min(edges[a][b] for a, b in path)
        for a, b in path:
            edges[a][b] -= increment
            edges[b][a] += increment
        flow += increment


def separator_floor(model, *, blocked=None):
    jobs, readers, progress = wan_jobs(model)
    outputs = [j.bytes_out for j in model.jobs]
    parent = {node: i for i, segments in progress.items() for node in segments}
    if blocked is None:
        blocked = tuple((start, start + CHUNK // INPUT_PORT) for start in model.arrivals)
    earliest = releases(jobs, blocked)
    completed = [tick + job.duration for tick, job in zip(earliest, jobs, strict=True)]
    floor = []
    for i, cut in enumerate(model.arrivals):
        reachable = [j for j in range(i) if all(completed[k] <= cut for k in readers[j])]
        missing = {j for j in progress if completed[progress[j][0]] > cut}
        groups = {}
        best = dict(bytes=SCRATCH + (i + 1) * CHUNK, retired=(), separator=(), forced=())
        for retired in range(len(reachable), 0, -1):
            raw = SCRATCH + (i + 1 - retired) * CHUNK
            if raw >= best["bytes"]:
                break
            for selected in combinations(reachable, retired):
                required = frozenset(k for j in selected for k in readers[j])
                if required not in groups:
                    impossible = demand(jobs, earliest, dict.fromkeys(required, cut), blocked)
                    if impossible is not None:
                        groups[required] = None
                    else:
                        forced = {parent[x] for x in closure(jobs, required)}
                        value, separator = minimum_live_separator(outputs, model.children, forced, missing)
                        groups[required] = value, separator, sorted(forced)
                witness = groups[required]
                if witness is not None and raw + witness[0] < best["bytes"]:
                    best = dict(bytes=raw + witness[0], retired=selected, separator=witness[1], forced=witness[2])
        floor.append(dict(tick=cut, missing=sorted(missing), tested=len(groups), **best))
    return dict(bound=max(x["bytes"] for x in floor), cuts=floor, names=[j.name for j in model.jobs])


def test_separator():
    # A fork shares its input allocation until the last outstanding reader.
    assert minimum_live_separator([512, 512, 512], ((1, 2), (), ()), {0}, {1, 2})[0] == 512
    # Two independent operands both survive until an unavailable join.
    assert minimum_live_separator([512, 512, 0], ((2,), (2,), ()), {0, 1}, {2})[0] == 1024
    # A consumed tensor may be replaced by a smaller downstream summary.
    assert minimum_live_separator([512, 64, 0], ((1,), (2,), ()), {0}, {2})[0] == 64


def independent_objects():
    """Transfer the separator to explicit objects and two events per task."""
    spec = json.loads(LIVE_PROTOCOL.read_bytes())
    original = read_case_file("reports/statistics/2026-12-16-live-cut-bounds/evidence.zip")
    assert original["protocol_sha256"] == sha256(LIVE_PROTOCOL.read_bytes()).hexdigest()
    affine = json.loads((LIVE_PROTOCOL.parents[2] / spec["affine_protocol"]).read_bytes())
    rows = []
    for (identity, tasks, objects), old in zip(short_graphs(spec, affine), original["small"], strict=True):
        assert all(old[k] == v for k, v in json.loads(json.dumps(identity)).items())
        n_events = 2 * len(tasks)
        limit = sum(o[3] for o in objects) + 1
        weights = [limit] * n_events + [o[3] for o in objects]
        children = [[] for _ in weights]
        for j in range(len(tasks)):
            # Finishing implies starting. A running task need not have
            # finished, and order-only dependencies carry no storage edge.
            children[2*j + 1].append(2*j)
        timed = []
        for i, (kind, anchor, readers, size) in enumerate(objects, start=n_events):
            children[i].extend(2*j + 1 for j in readers)
            if kind == "time":
                timed.append((i, anchor))
            else:
                children[2*anchor + int(kind == "end")].append(i)
        for record in old["deadlines"]:
            horizon, optimum = record["horizon"], record["optimum"]
            if optimum is None:
                continue
            earliest, latest, _, _ = graph_windows(tasks, objects, horizon)
            first_events = [x for t, j in zip(tasks, earliest, strict=True) for x in (j, j + t.ticks)]
            last_events = [x for t, j in zip(tasks, latest, strict=True) for x in (j, j + t.ticks)]
            best = 0
            for cut in range(horizon):
                forced = {j for j, t in enumerate(last_events) if t <= cut}
                forced.update(j for j, t in timed if t <= cut)
                missing = {j for j, t in enumerate(first_events) if t > cut}
                value, chosen = minimum_live_separator(weights, children, forced, missing)
                assert all(j >= n_events for j in chosen)
                best = max(best, value)
            assert best <= optimum
            rows.append(dict(**identity, deadline=horizon, exact=optimum,
                             earlier=record["bound"]["minimum"], separator=best))
    print("independent deadline controls", len(rows), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = WAN.read_bytes()
    archive = json.loads(prior)
    result = replay(archive)
    test_separator()
    projections = []
    unique = set()
    for c in result:
        setting = Scenario(**c["scenario"])
        key = (c["route"], setting.pitch, setting.separation, setting.read, c["split"])
        if key in unique:
            continue
        unique.add(key)
        model = Model(c["route"], setting, c["split"])
        floor = separator_floor(model)
        for d in result:
            cfg = d["scenario"]
            if (d["route"], cfg["pitch"], cfg["separation"], cfg["read"], d["split"]) == key:
                if d["outcomes"]["physical"]["feasible"]:
                    assert floor["bound"] <= cfg["capacity"]
        projections.append(dict(route=c["route"], scenario=c["scenario"], split=c["split"], **floor))
        print("separator", key, floor["bound"], flush=True)
    boundary = Scenario(640, 128, 12 * 1024, 128)
    diagnostics = []
    for feedback in (True, False):
        for selected in (None, (10,), (7, 10), (8, 10), (9, 10), (7, 8, 10), (7, 9, 10),
                         (8, 9, 10), (7, 8, 9, 10)):
            model = CapacityModel("winograd", boundary, True, "intakes", feedback, selected)
            outcome = explore(model)
            model.live.cache_clear()
            diagnostics.append(dict(feedback=feedback, limited_at=selected, **outcome))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(parent_sha256=sha256(prior).hexdigest(), cases=result,
                                           diagnostics=diagnostics, separator=projections, independent=independent_objects()),
                                      separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
